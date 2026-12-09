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
#include "velox/experimental/ucx-exchange/ExchangeCompressionWire.h"
#include "velox/experimental/ucx-exchange/UcxExchangeQueue.h"
#include "velox/experimental/ucx-exchange/UcxPartitionedOutput.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestHelpers.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#if __has_include(<cudf/detail/fused_for.hpp>)
#define VELOX_UCX_TEST_HAS_FUSED_FOR 1
#include <cudf/detail/fused_for.hpp>
#else
#define VELOX_UCX_TEST_HAS_FUSED_FOR 0
#endif
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <rmm/cuda_stream.hpp>
#include <cstring>
#include <limits>
#include <utility>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/exec/Driver.h"
#include "velox/exec/RoundRobinPartitionFunction.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/vector/CudfVector.h"
#include "velox/vector/VectorStream.h"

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
        task_, core::PartitionedOutputNode::Kind::kPartitioned, partitions, 1);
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
    const auto type = emptyLayout ? ROW({}, {}) : ROW("c0", INTEGER());
    auto output = start(config, partitions, type);
    const auto rows = static_cast<vector_size_t>(values.size());
    std::vector<std::unique_ptr<cudf::column>> columns;
    if (!emptyLayout) {
      columns.push_back(makeColumn(values, stream_));
    }
    auto table = std::make_unique<cudf::table>(std::move(columns));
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
        Packet packet{nullptr, 0, destination};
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

  PackedTableWithStreamPtr restore(Packet& packet) {
    auto received = restoreExchangePayload(
        std::move(packet.data->metadata),
        std::move(packet.data->gpu_data),
        consumer_,
        packet.rows);
    // The restored table must stay valid after the received buffers are gone.
    packet.data.reset();
    return received;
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
      auto received = restore(packet);
      EXPECT_EQ(received->packedTable != nullptr, storage == Storage::kPacked);
      EXPECT_EQ(received->table != nullptr, storage == Storage::kOwning);
      EXPECT_EQ(received->stream, consumer_);
      EXPECT_EQ(received->numRows, packet.rows);
      EXPECT_EQ(received->tableView().num_rows(), packet.rows);
      // Queue accounting counts the GPU memory that holds the table.
      EXPECT_GE(received->gpuDataSize(), packet.rows * sizeof(int32_t));
      uncompressedBytes += static_cast<int64_t>(cudf::packed_size(
          received->tableView(),
          consumer_,
          cudf::get_current_device_resource_ref()));
      const auto column = readColumn(received->tableView().column(0));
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

  static std::vector<const char*> modes() {
    std::vector<const char*> result{"none", "cascaded"};
#if VELOX_UCX_TEST_HAS_FUSED_FOR
    result.push_back("fused-for-bitpacked");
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
      parseExchangeCompression("fused-for-bitpacked"),
      ExchangeCompression::kFusedFor);
#else
  VELOX_ASSERT_USER_THROW(
      parseExchangeCompression("fused-for-bitpacked"),
      "Fused FOR exchange compression is not available in this build");
#endif

  CudfConfig::getInstance().exchangeCompression = "cascaded";
  for (const auto* value : {"", "true", "fused-for", "cascaded,none"}) {
    SCOPED_TRACE(value);
    const std::string error{fmt::format(
        "Unsupported cuDF exchange compression, expected none, "
        "cascaded or fused-for-bitpacked: {}",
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
  auto received = restore(packets[0]);
  ASSERT_TRUE(received->packedTable);
  EXPECT_EQ(received->packedTable->data.gpu_data.get(), buffer);
  EXPECT_EQ(readColumn(received->tableView().column(0)), values);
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
    }
    EXPECT_EQ(restoreAll(packets, Storage::kOwning), values);
  }
}

TEST_F(ExchangeCompressionTest, cascadedRoundTripsIncompressibleData) {
  const auto values = incompressibleValues();
  auto packets =
      produce(values, {{CudfConfig::kUcxExchangeCompression, "cascaded"}});
  ASSERT_EQ(packets.size(), 1);
  // cuDF stores the blocks that Cascaded does not shrink as they are.
  EXPECT_LE(
      packets[0].data->gpu_data->size(),
      values.size() * sizeof(int32_t) + 1024);
  EXPECT_EQ(restoreAll(packets, Storage::kOwning), values);
}

#if VELOX_UCX_TEST_HAS_FUSED_FOR
TEST_F(ExchangeCompressionTest, fusedForRoundTrip) {
  const auto values = compressibleValues();
  for (int partitions : {1, 2}) {
    SCOPED_TRACE(partitions);
    auto packets = produce(
        values,
        {{CudfConfig::kUcxExchangeCompression, "fused-for-bitpacked"}},
        partitions);
    ASSERT_EQ(packets.size(), partitions);
    for (const auto& packet : packets) {
      // The operator encodes 32 KiB tiles of 8192 values, each in five bits.
      const auto metadata = unwrapExchangePayloadMetadata(
          std::make_unique<std::vector<uint8_t>>(*packet.data->metadata));
      ASSERT_EQ(metadata.codec, ExchangePayloadCodec::kFusedFor);
      std::vector<cudf::detail::fused_for_segment> segments(
          metadata.auxiliaryCount);
      CUDF_CUDA_TRY(cudaMemcpy(
          segments.data(),
          packet.data->gpu_data->data(),
          segments.size() * sizeof(segments.front()),
          cudaMemcpyDeviceToHost));
      EXPECT_EQ(segments.size(), packet.rows / 8192);
      for (const auto& segment : segments) {
        EXPECT_EQ(segment.element_count, 8192);
        EXPECT_EQ(segment.layout, cudf::detail::fused_for_layout::bitpacked);
        EXPECT_EQ(segment.wire_width, 5);
      }
    }
    EXPECT_EQ(restoreAll(packets, Storage::kPacked), values);
  }
}
#endif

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
        auto received = restore(packet);
        ASSERT_TRUE(received->packedTable);
        EXPECT_EQ(received->tableView().num_columns(), 0);
        rows += received->numRows;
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
          readColumn(restore(packets[0])->tableView().column(0)),
          std::vector<int32_t>{7});
    }
    {
      auto packets = produce(values, config, 3);
      std::vector<vector_size_t> rows;
      std::vector<int32_t> restored;
      for (auto& packet : packets) {
        rows.push_back(packet.rows);
        const auto column = readColumn(restore(packet)->tableView().column(0));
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
        values,
        {{CudfConfig::kUcxExchangeCompression, "fused-for-bitpacked"}},
        2);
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
    // A segment count whose descriptors cannot fit in the received data.
    auto packed = cudf::pack(cudf::table_view{}, stream_);
    Packet packet{
        std::make_shared<cudf::packed_columns>(
            wrapExchangePayloadMetadata(
                std::move(packed.metadata),
                ExchangePayloadCodec::kFusedFor,
                0,
                std::numeric_limits<std::size_t>::max()),
            std::move(packed.gpu_data)),
        0,
        0};
    EXPECT_THROW(restore(packet), cudf::logic_error);
  }
#endif
}

} // namespace
} // namespace facebook::velox::ucx_exchange
