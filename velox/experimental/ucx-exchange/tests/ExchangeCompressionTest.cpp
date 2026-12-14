/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/ucx-exchange/ExchangeCompression.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"
#include "velox/experimental/ucx-exchange/UcxPartitionedOutput.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestHelpers.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#if __has_include(<cudf/fused_for.hpp>)
#define VELOX_UCX_TEST_HAS_FUSED_FOR 1
#include <cudf/fused_for.hpp>
#else
#define VELOX_UCX_TEST_HAS_FUSED_FOR 0
#endif
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <rmm/cuda_stream.hpp>
#include <cstring>
#include <utility>
#include <variant>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/exec/Driver.h"
#include "velox/exec/RoundRobinPartitionFunction.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"
#include "velox/vector/VectorStream.h"
#include "velox/vector/tests/utils/VectorMaker.h"

namespace facebook::velox::ucx_exchange {
namespace {

using cudf_velox::CudfConfig;

class ExchangeCompressionTest : public testing::Test {
 protected:
  using Config = std::unordered_map<std::string, std::string>;

  // One payload the operator enqueued for a destination.
  struct Packet {
    std::shared_ptr<cudf::packed_columns> data;
    vector_size_t rows;
    int destination;
    // Compression mode of the query that produced the packet.
    ExchangeCompression compression;
  };

  // How the receiver stores a restored table.
  enum class Storage {
    // The received packed buffer, or the one fused FOR decoding produced.
    kPacked,
    // An owning cudf::table that cuDF decompressed into.
    kOwning,
  };

  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    auto& config = CudfConfig::getInstance();
    previousCompression_ = config.exchangeCompression;
    previousExchange_ = config.exchange;
    config.exchangeCompression = "none";
    config.exchange = true;
    pool_ = memory::memoryManager()->addLeafPool();
    manager_ = UcxOutputQueueManager::getInstanceRef();
  }

  void TearDown() override {
    for (const auto& [id, partitions] : tasks_) {
      for (int destination = 0; destination < partitions; ++destination) {
        manager_->deleteResults(id, destination);
      }
      manager_->removeTask(id);
    }
    auto& config = CudfConfig::getInstance();
    config.exchangeCompression = previousCompression_;
    config.exchange = previousExchange_;
  }

  std::unique_ptr<UcxPartitionedOutput>
  start(const Config& config, int partitions, const RowTypePtr& type) {
    taskId_ = "exchange-compression-test-" + std::to_string(tasks_.size());
    // Without keys, PlanBuilder gives the output a gather spec, which means a
    // single destination. Rows spread over several destinations without keys
    // are round robin, as for an arbitrary distribution in a real plan.
    task_ = createPartitionedOutputTask(
        taskId_,
        pool_,
        type,
        partitions,
        {},
        FOUR_GBYTES,
        config,
        /*replicateNullsAndAny=*/false,
        partitions > 1
            ? std::make_shared<exec::RoundRobinPartitionFunctionSpec>()
            : nullptr);
    manager_->initializeTask(
        task_,
        core::PartitionedOutputNode::Kind::kPartitioned,
        partitions,
        1,
        /*transportOptions=*/"");
    tasks_.emplace_back(taskId_, partitions);
    driver_ = std::make_shared<exec::DriverCtx>(
        task_, 0, 0, exec::kUngroupedGroupId, 0);
    auto plan = std::dynamic_pointer_cast<const core::PartitionedOutputNode>(
        task_->planFragment().planNode);
    return std::make_unique<UcxPartitionedOutput>(
        0, driver_.get(), plan, /*eagerFlush=*/false, manager_);
  }

  // Runs `values` through an exchange output operator with `config` and
  // returns the packets it enqueued, by destination.
  std::vector<Packet> produce(
      const std::vector<int32_t>& values,
      const Config& config = {},
      int partitions = 1,
      bool emptyLayout = false) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    if (!emptyLayout) {
      columns.push_back(makeColumn(values, stream_));
    }
    return produceTable(
        emptyLayout ? ROW({}, {}) : ROW("c0", INTEGER()),
        static_cast<vector_size_t>(values.size()),
        std::make_unique<cudf::table>(std::move(columns)),
        config,
        partitions);
  }

  // Runs `table`, `rows` rows of `type`, through an exchange output operator
  // with `config` and returns the packets it enqueued, by destination.
  std::vector<Packet> produceTable(
      const RowTypePtr& type,
      vector_size_t rows,
      std::unique_ptr<cudf::table> table,
      const Config& config,
      int partitions) {
    auto output = start(config, partitions, type);
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream_.value()));
    auto input = std::make_shared<cudf_velox::CudfVector>(
        output->pool(), type, rows, std::move(table), stream_);
    output->addInput(std::move(input));
    output->noMoreInput();
    while (!output->isFinished()) {
      output->getOutput();
    }
    lastRuntimeStats_ = output->stats(false).runtimeStats;

    std::vector<Packet> packets;
    for (int destination = 0; destination < partitions; ++destination) {
      while (true) {
        Packet packet{
            nullptr,
            0,
            destination,
            exchangeCompression(task_->queryCtx()->queryConfig())};
        manager_->getData(
            taskId_,
            destination,
            [&packet](
                std::shared_ptr<cudf::packed_columns> data,
                vector_size_t rows,
                std::vector<int64_t>) {
              packet.data = std::move(data);
              packet.rows = rows;
            });
        if (!packet.data) {
          break;
        }
        packets.push_back(std::move(packet));
      }
    }
    return packets;
  }

  RestoredTable restore(Packet& packet) {
    auto received = restoreExchangePayload(
        std::move(*packet.data),
        packet.compression,
        consumer_,
        cudf::get_current_device_resource_ref());
    // The restored table must stay valid after the received buffers are gone.
    packet.data.reset();
    return received;
  }

  static cudf::table_view viewOf(const RestoredTable& table) {
    if (const auto* packed =
            std::get_if<std::unique_ptr<cudf::packed_table>>(&table)) {
      return (*packed)->table;
    }
    return std::get<std::unique_ptr<cudf::table>>(table)->view();
  }

  // Restores `packets` on a stream other than the producer's and returns
  // their values in order. Checks each table's row count and storage, and
  // that the operator counted the bytes of every packet when it compresses.
  std::vector<int32_t> restoreAll(
      std::vector<Packet>& packets,
      Storage storage,
      bool compressing = true) {
    std::vector<int32_t> values;
    int64_t uncompressedBytes = 0;
    int64_t sentBytes = 0;
    for (auto& packet : packets) {
      sentBytes += static_cast<int64_t>(packet.data->gpu_data->size());
      const auto received = restore(packet);
      EXPECT_EQ(
          std::holds_alternative<std::unique_ptr<cudf::packed_table>>(received),
          storage == Storage::kPacked);
      const auto view = viewOf(received);
      EXPECT_EQ(view.num_rows(), packet.rows);
      uncompressedBytes += static_cast<int64_t>(cudf::packed_size(
          view, consumer_, cudf::get_current_device_resource_ref()));
      const auto column = readColumn(view.column(0));
      values.insert(values.end(), column.begin(), column.end());
    }
    const std::string inputName{
        IterativeVectorSerializer::kCompressionInputBytes};
    const std::string sentName{IterativeVectorSerializer::kCompressedBytes};
    if (!compressing) {
      EXPECT_FALSE(lastRuntimeStats_.contains(inputName));
      EXPECT_FALSE(lastRuntimeStats_.contains(sentName));
      return values;
    }
    EXPECT_EQ(lastRuntimeStats_.at(inputName).sum, uncompressedBytes);
    EXPECT_EQ(lastRuntimeStats_.at(sentName).sum, sentBytes);
    return values;
  }

  static std::unique_ptr<cudf::column> makeColumn(
      const std::vector<int32_t>& values,
      cuda::stream_ref stream) {
    auto column = cudf::make_fixed_width_column(
        cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(values.size()),
        cudf::mask_state::UNALLOCATED,
        stream,
        cudf::get_current_device_resource_ref());
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        column->mutable_view().data<int32_t>(),
        values.data(),
        values.size() * sizeof(int32_t),
        cudaMemcpyHostToDevice,
        stream.get()));
    return column;
  }

  std::vector<int32_t> readColumn(const cudf::column_view& column) {
    std::vector<int32_t> values(column.size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        values.data(),
        column.data<int32_t>(),
        values.size() * sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        consumer_.value()));
    consumer_.synchronize();
    return values;
  }

  // Values that Cascaded and fused FOR both compress. Each 32 KiB tile holds
  // -10 through 21, so fused FOR needs exactly five bits per value, and the
  // row count divides evenly between two destinations.
  static std::vector<int32_t> compressibleValues() {
    std::vector<int32_t> values(65'536);
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<int32_t>(i % 32) - 10;
    }
    return values;
  }

  // Pseudo-random values over the full 32-bit range, which Cascaded does not
  // shrink.
  static std::vector<int32_t> incompressibleValues() {
    std::vector<int32_t> values(65'536);
    uint32_t state = 0x9e3779b9;
    for (auto& value : values) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      std::memcpy(&value, &state, sizeof(value));
    }
    return values;
  }

  // Every type the cuDF interop maps, with nulls in each column, and a column
  // whose values frame of reference narrows.
  RowVectorPtr allTypes(vector_size_t size) {
    test::VectorMaker maker(pool_.get());
    auto nullEvery = [](int n) {
      return [n](vector_size_t row) { return row % n == 0; };
    };
    std::vector<std::optional<std::string>> strings(size);
    for (vector_size_t row = 0; row < size; ++row) {
      if (row % 29 != 0) {
        strings[row] = row % 5 == 0
            ? std::string("a string longer than the inline limit ") +
                std::to_string(row)
            : std::to_string(row % 97);
      }
    }
    auto structColumn = maker.rowVector(
        {"x", "y"},
        {maker.flatVector<int64_t>(
             size, [](auto row) { return row * 3; }, nullEvery(31)),
         maker.flatVectorNullable<std::string>(strings)});
    for (vector_size_t row = 0; row < size; row += 37) {
      structColumn->setNull(row, true);
    }
    return maker.rowVector(
        {"b",
         "i8",
         "i16",
         "i32",
         "i64",
         "f32",
         "f64",
         "s",
         "ts",
         "d",
         "dec64",
         "dec128",
         "arr",
         "st",
         "narrow"},
        {maker.flatVector<bool>(
             size, [](auto row) { return row % 3 == 0; }, nullEvery(7)),
         maker.flatVector<int8_t>(
             size,
             [](auto row) { return static_cast<int8_t>(row % 50 - 20); },
             nullEvery(11)),
         maker.flatVector<int16_t>(
             size,
             [](auto row) { return static_cast<int16_t>(row % 1000); },
             nullEvery(13)),
         maker.flatVector<int32_t>(
             size,
             [](auto row) { return static_cast<int32_t>(row * 7919); },
             nullEvery(5)),
         maker.flatVector<int64_t>(
             size,
             [](auto row) { return 1'000'000'000'000LL + row % 4096; },
             nullEvery(17)),
         maker.flatVector<float>(
             size, [](auto row) { return row * 0.5f; }, nullEvery(19)),
         maker.flatVector<double>(
             size, [](auto row) { return row * 0.25; }, nullEvery(23)),
         maker.flatVectorNullable<std::string>(strings),
         maker.flatVector<Timestamp>(
             size,
             [](auto row) {
               return Timestamp(1'700'000'000 + row, (row % 1000) * 1000);
             },
             nullEvery(41)),
         maker.flatVector<int32_t>(
             size,
             [](auto row) { return 19'000 + row % 400; },
             nullEvery(43),
             DATE()),
         maker.flatVector<int64_t>(
             size,
             [](auto row) { return static_cast<int64_t>(row) * 101 - 5000; },
             nullEvery(47),
             DECIMAL(10, 2)),
         maker.flatVector<int128_t>(
             size,
             [](auto row) {
               return HugeInt::build(row % 3, static_cast<uint64_t>(row) * 7);
             },
             nullEvery(53),
             DECIMAL(30, 5)),
         maker.arrayVector<int32_t>(
             size,
             [](auto row) { return row % 4; },
             [](auto index) { return static_cast<int32_t>(index % 100); },
             nullEvery(9),
             [](auto index) { return index % 13 == 0; }),
         structColumn,
         maker.flatVector<int32_t>(
             size,
             [](auto row) { return static_cast<int32_t>(row % 32) - 10; },
             nullEvery(59))});
  }

  static std::vector<const char*> modes() {
    std::vector<const char*> result{"none", "cascaded"};
#if VELOX_UCX_TEST_HAS_FUSED_FOR
    result.push_back("fused-for");
#endif
    return result;
  }

  rmm::cuda_stream stream_;
  rmm::cuda_stream consumer_;
  std::shared_ptr<memory::MemoryPool> pool_;
  std::shared_ptr<UcxOutputQueueManager> manager_;
  std::shared_ptr<exec::Task> task_;
  std::shared_ptr<exec::DriverCtx> driver_;
  std::string taskId_;
  std::vector<std::pair<std::string, int>> tasks_;
  std::string previousCompression_;
  bool previousExchange_;
  // Runtime statistics of the operator run by the last produce() call.
  std::unordered_map<std::string, RuntimeMetric> lastRuntimeStats_;
};

TEST_F(ExchangeCompressionTest, parsesModes) {
  EXPECT_EQ(parseExchangeCompression("none"), ExchangeCompression::kNone);
  EXPECT_EQ(
      parseExchangeCompression("cascaded"), ExchangeCompression::kCascaded);
#if VELOX_UCX_TEST_HAS_FUSED_FOR
  EXPECT_EQ(
      parseExchangeCompression("fused-for"), ExchangeCompression::kFusedFor);
#else
  VELOX_ASSERT_USER_THROW(
      parseExchangeCompression("fused-for"),
      "Fused FOR exchange compression is not available in this build");
#endif

  CudfConfig::getInstance().exchangeCompression = "cascaded";
  for (const auto* value :
       {"", "true", "fused-for-bitpacked", "cascaded,none"}) {
    SCOPED_TRACE(value);
    const std::string error{fmt::format(
        "Unsupported cuDF exchange compression, expected none, "
        "cascaded or fused-for: {}",
        value)};
    VELOX_ASSERT_USER_THROW(parseExchangeCompression(value), error);
    VELOX_ASSERT_USER_THROW(
        CudfConfig::getInstance().initialize(
            {{CudfConfig::kUcxExchangeCompression, value}}),
        error);
    VELOX_ASSERT_USER_THROW(
        start(
            {{CudfConfig::kUcxExchangeCompression, value}},
            1,
            ROW("c0", INTEGER())),
        error);
  }
  EXPECT_EQ(CudfConfig::getInstance().exchangeCompression, "cascaded");
}

TEST_F(ExchangeCompressionTest, noneKeepsReceivedBuffer) {
  const auto values = compressibleValues();
  auto packets = produce(values);
  ASSERT_EQ(packets.size(), 1);
  const auto* buffer = packets[0].data->gpu_data.get();
  const auto received = restore(packets[0]);
  const auto& packed = std::get<std::unique_ptr<cudf::packed_table>>(received);
  EXPECT_EQ(packed->data.gpu_data.get(), buffer);
  EXPECT_EQ(readColumn(packed->table.column(0)), values);
  EXPECT_FALSE(lastRuntimeStats_.contains(
      std::string(IterativeVectorSerializer::kCompressedBytes)));
}

TEST_F(ExchangeCompressionTest, cascadedRoundTrip) {
  const auto values = compressibleValues();
  for (int partitions : {1, 2}) {
    SCOPED_TRACE(partitions);
    auto packets = produce(
        values,
        {{CudfConfig::kUcxExchangeCompression, "cascaded"}},
        partitions);
    ASSERT_EQ(packets.size(), partitions);
    for (const auto& packet : packets) {
      EXPECT_LT(
          packet.data->gpu_data->size(), packet.rows * sizeof(int32_t) / 2);
      // The queued payload holds no more memory than its compressed bytes.
      EXPECT_EQ(
          packet.data->gpu_data->capacity(), packet.data->gpu_data->size());
    }
    EXPECT_EQ(restoreAll(packets, Storage::kOwning), values);
  }
  {
    // A receiver in another mode rejects compressed data.
    auto packets =
        produce(values, {{CudfConfig::kUcxExchangeCompression, "cascaded"}});
    ASSERT_EQ(packets.size(), 1);
    packets[0].compression = ExchangeCompression::kNone;
    VELOX_ASSERT_USER_THROW(
        restore(packets[0]),
        "Workers receiving Cascaded exchange data must use cascaded "
        "compression: cudf.exchange_compression");
  }
}

TEST_F(ExchangeCompressionTest, cascadedRoundTripsDataItCannotShrink) {
  const auto values = incompressibleValues();
  auto packets =
      produce(values, {{CudfConfig::kUcxExchangeCompression, "cascaded"}});
  ASSERT_EQ(packets.size(), 1);
  EXPECT_LE(
      packets[0].data->gpu_data->size(),
      values.size() * sizeof(int32_t) + 1024);
  EXPECT_EQ(restoreAll(packets, Storage::kOwning), values);
}

TEST_F(ExchangeCompressionTest, cascadedSendsVeryWideTablesUncompressed) {
  // Cascaded describes every region of a table in its metadata, so for a table
  // this wide the metadata would not fit in the exchange's metadata message,
  // though the uncompressed metadata takes less than half of it. Each column
  // is large enough for Cascaded to compress. Such a table is sent
  // uncompressed, which a Cascaded receiver reads.
  constexpr int kColumns = 12'000;
  const std::vector<int32_t> values(1'024, 7);
  std::vector<std::string> names;
  std::vector<std::unique_ptr<cudf::column>> columns;
  for (int i = 0; i < kColumns; ++i) {
    names.push_back(fmt::format("c{}", i));
    columns.push_back(makeColumn(values, stream_));
  }
  auto packets = produceTable(
      ROW(std::move(names), INTEGER()),
      static_cast<vector_size_t>(values.size()),
      std::make_unique<cudf::table>(std::move(columns)),
      {{CudfConfig::kUcxExchangeCompression, "cascaded"}},
      1);
  ASSERT_EQ(packets.size(), 1);
  EXPECT_LE(packets[0].data->metadata->size(), kMaxMetaBufSize / 2);
  EXPECT_EQ(viewOf(restore(packets[0])).num_columns(), kColumns);
}

#if VELOX_UCX_TEST_HAS_FUSED_FOR
TEST_F(ExchangeCompressionTest, fusedForRoundTrip) {
  const auto values = compressibleValues();
  for (int partitions : {1, 2}) {
    SCOPED_TRACE(partitions);
    auto packets = produce(
        values,
        {{CudfConfig::kUcxExchangeCompression, "fused-for"}},
        partitions);
    ASSERT_EQ(packets.size(), partitions);
    for (const auto& packet : packets) {
      // Five bits per value, with room for the segment descriptors.
      EXPECT_TRUE(cudf::experimental::is_fused_for(*packet.data->metadata));
      EXPECT_LT(
          packet.data->gpu_data->size(), packet.rows * sizeof(int32_t) / 4);
    }
    EXPECT_EQ(restoreAll(packets, Storage::kPacked), values);
  }
}
#endif

TEST_F(ExchangeCompressionTest, allTypesRoundTrip) {
  // Every type, with nulls, through the operator and the receive path, packed
  // for one destination and split at rows that are not multiples of 32.
  constexpr vector_size_t kRows = 20'000;
  const auto input = allTypes(kRows);
  const auto type = asRowType(input->type());
  const auto mr = cudf::get_current_device_resource_ref();
  for (const auto* mode : modes()) {
    SCOPED_TRACE(mode);
    for (int partitions : {1, 3}) {
      SCOPED_TRACE(partitions);
      auto packets = produceTable(
          type,
          kRows,
          cudf_velox::with_arrow::toCudfTable(input, pool_.get(), stream_, mr),
          {{CudfConfig::kUcxExchangeCompression, mode}},
          partitions);
      ASSERT_EQ(packets.size(), partitions);
      vector_size_t base = 0;
      for (auto& packet : packets) {
        const auto actual = cudf_velox::with_arrow::toVeloxColumn(
            viewOf(restore(packet)), pool_.get(), type, "", consumer_, mr);
        consumer_.synchronize();
        ASSERT_EQ(actual->size(), packet.rows);
        for (vector_size_t row = 0; row < actual->size(); ++row) {
          ASSERT_TRUE(input->equalValueAt(actual.get(), base + row, row))
              << "row " << base + row << ": expected "
              << input->toString(base + row) << ", got "
              << actual->toString(row);
        }
        base += actual->size();
      }
      EXPECT_EQ(base, kRows);
    }
  }
}

TEST_F(ExchangeCompressionTest, emptyLayoutKeepsProducerRows) {
  for (const auto* mode : modes()) {
    SCOPED_TRACE(mode);
    for (int partitions : {1, 2}) {
      SCOPED_TRACE(partitions);
      auto packets = produce(
          std::vector<int32_t>(7),
          {{CudfConfig::kUcxExchangeCompression, mode}},
          partitions,
          true);
      ASSERT_EQ(packets.size(), partitions);
      vector_size_t rows = 0;
      for (auto& packet : packets) {
        EXPECT_EQ(packet.data->gpu_data->size(), 0);
        EXPECT_EQ(viewOf(restore(packet)).num_columns(), 0);
        rows += packet.rows;
      }
      EXPECT_EQ(rows, 7);
    }
  }
}

TEST_F(ExchangeCompressionTest, unevenSplitSkipsEmptyDestinations) {
  auto values = compressibleValues();
  values.push_back(7);
  for (const auto* mode : modes()) {
    SCOPED_TRACE(mode);
    const Config config{{CudfConfig::kUcxExchangeCompression, mode}};
    {
      // One row over three destinations leaves the first two empty.
      auto packets = produce({7}, config, 3);
      ASSERT_EQ(packets.size(), 1);
      EXPECT_EQ(packets[0].destination, 2);
      EXPECT_EQ(packets[0].rows, 1);
      EXPECT_EQ(
          readColumn(viewOf(restore(packets[0])).column(0)),
          std::vector<int32_t>{7});
    }
    {
      auto packets = produce(values, config, 3);
      std::vector<vector_size_t> rows;
      std::vector<int32_t> restored;
      for (auto& packet : packets) {
        rows.push_back(packet.rows);
        const auto column = readColumn(viewOf(restore(packet)).column(0));
        restored.insert(restored.end(), column.begin(), column.end());
      }
      EXPECT_THAT(rows, testing::ElementsAre(21'845, 21'846, 21'846));
      EXPECT_EQ(restored, values);
    }
  }
}

TEST_F(ExchangeCompressionTest, emptyInputProducesNoPackets) {
  for (const auto* mode : modes()) {
    SCOPED_TRACE(mode);
    for (int partitions : {1, 2}) {
      EXPECT_TRUE(
          produce({}, {{CudfConfig::kUcxExchangeCompression, mode}}, partitions)
              .empty());
    }
  }
}

TEST_F(ExchangeCompressionTest, queryOverridesProcessDefault) {
  const auto values = compressibleValues();
  CudfConfig::getInstance().initialize(
      {{CudfConfig::kUcxExchangeCompression, "cascaded"}});
  // An unrelated initialization keeps the configured default.
  CudfConfig::getInstance().initialize({});
  EXPECT_EQ(CudfConfig::getInstance().exchangeCompression, "cascaded");
  {
    auto packets = produce(values, {}, 2);
    EXPECT_EQ(restoreAll(packets, Storage::kOwning), values);
  }
  {
    auto packets =
        produce(values, {{CudfConfig::kUcxExchangeCompression, "none"}}, 2);
    EXPECT_EQ(restoreAll(packets, Storage::kPacked, false), values);
  }
#if VELOX_UCX_TEST_HAS_FUSED_FOR
  {
    auto packets = produce(
        values, {{CudfConfig::kUcxExchangeCompression, "fused-for"}}, 2);
    EXPECT_EQ(restoreAll(packets, Storage::kPacked), values);
  }
#endif
  EXPECT_EQ(CudfConfig::getInstance().exchangeCompression, "cascaded");
}

TEST_F(ExchangeCompressionTest, rejectsCorruptPayloads) {
  const auto values = compressibleValues();
  {
    auto packets =
        produce(values, {{CudfConfig::kUcxExchangeCompression, "cascaded"}});
    ASSERT_EQ(packets.size(), 1);
    auto& data = *packets[0].data->gpu_data;
    data.resize(data.size() - 1, stream_);
    EXPECT_THROW(restore(packets[0]), cudf::logic_error);
  }
#if VELOX_UCX_TEST_HAS_FUSED_FOR
  {
    auto packets =
        produce(values, {{CudfConfig::kUcxExchangeCompression, "fused-for"}});
    ASSERT_EQ(packets.size(), 1);
    // The segment descriptors no longer fit in the received data.
    packets[0].data->gpu_data->resize(0, stream_);
    EXPECT_THROW(restore(packets[0]), cudf::logic_error);
  }
#endif
}

} // namespace
} // namespace facebook::velox::ucx_exchange
