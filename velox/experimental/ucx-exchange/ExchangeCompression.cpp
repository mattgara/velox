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

#include "velox/common/base/Exceptions.h"
#include "velox/experimental/ucx-exchange/ExchangeCompressionWire.h"
#include "velox/experimental/ucx-exchange/UcxExchangeQueue.h"

#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#if __has_include(<cudf/detail/fused_for.hpp>)
#define VELOX_UCX_HAS_FUSED_FOR 1
#include <cudf/detail/fused_for.hpp>
#else
#define VELOX_UCX_HAS_FUSED_FOR 0
#endif

#include <utility>

#include "velox/experimental/cudf/CudfNoDefaults.h"

namespace facebook::velox::ucx_exchange {
namespace {

using cudf_velox::tempMrs;
using cudf_velox::withTempMr;

constexpr std::string_view kFusedForUnavailable{
    "Fused FOR exchange compression is not available in this build"};

PackedExchangePayload uncompressedPayload(cudf::packed_columns packed) {
  const auto size = packed.gpu_data->size();
  return {std::make_unique<cudf::packed_columns>(std::move(packed)), size};
}

// Compresses the regions of `input` that Cascaded shrinks enough and leaves the
// others uncompressed.
PackedExchangePayload packCascaded(
    cudf::table_view input,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // The plan does not outlive this call, so it allocates temporary memory.
  const auto plan = cudf::experimental::prepare_pack(
      input,
      {.compression = cudf::experimental::pack_compression::automatic},
      stream,
      tempMrs());
  const auto sizes = plan.sizes();
  auto data =
      std::make_unique<rmm::device_buffer>(sizes.payload_bytes, stream, mr);
  auto result = cudf::experimental::pack_into(
      plan, {static_cast<uint8_t*>(data->data()), data->size()}, tempMrs());
  // The planned size is an upper bound for compressed output.
  data->resize(result.payload_bytes, stream);
  auto metadata = wrapExchangePayloadMetadata(
      std::make_unique<std::vector<uint8_t>>(std::move(result.metadata)),
      ExchangePayloadCodec::kCascaded,
      sizes.uncompressed_payload_bytes,
      0);
  return {
      std::make_unique<cudf::packed_columns>(
          std::move(metadata), std::move(data)),
      sizes.uncompressed_payload_bytes};
}

std::unique_ptr<PackedTableWithStream> keepPacked(
    cudf::packed_columns packed,
    cuda::stream_ref stream,
    vector_size_t numRows) {
  auto view = cudf::unpack(packed);
  return std::make_unique<PackedTableWithStream>(
      std::make_unique<cudf::packed_table>(
          cudf::packed_table{view, std::move(packed)}),
      stream,
      numRows);
}

#if VELOX_UCX_HAS_FUSED_FOR
constexpr cudf::detail::fused_for_options kFusedForOptions{
    .tile_bytes = 32 * 1024};

PackedExchangePayload fusedForPayload(
    cudf::detail::fused_for_packed_columns packed) {
  auto metadata = wrapExchangePayloadMetadata(
      std::move(packed.metadata),
      ExchangePayloadCodec::kFusedFor,
      packed.logical_data_size,
      packed.segment_count);
  return {
      std::make_unique<cudf::packed_columns>(
          std::move(metadata), std::move(packed.wire_data)),
      packed.logical_data_size};
}
#endif

} // namespace

ExchangeCompression parseExchangeCompression(std::string_view value) {
  if (value == "none") {
    return ExchangeCompression::kNone;
  }
  if (value == "cascaded") {
    return ExchangeCompression::kCascaded;
  }
  if (value == "fused-for-bitpacked") {
    VELOX_USER_CHECK(VELOX_UCX_HAS_FUSED_FOR, kFusedForUnavailable);
    return ExchangeCompression::kFusedFor;
  }
  VELOX_USER_FAIL(
      "Unsupported cuDF exchange compression, expected none, cascaded or "
      "fused-for-bitpacked: {}",
      value);
}

PackedExchangePayload packExchangePayload(
    cudf::table_view input,
    ExchangeCompression compression,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // A table without columns has no data to compress, and fused FOR needs a
  // column.
  switch (input.num_columns() == 0 ? ExchangeCompression::kNone : compression) {
    case ExchangeCompression::kNone:
      return uncompressedPayload(cudf::pack(input, stream, withTempMr(mr)));
    case ExchangeCompression::kCascaded:
      return packCascaded(input, stream, mr);
    case ExchangeCompression::kFusedFor:
#if VELOX_UCX_HAS_FUSED_FOR
      return fusedForPayload(
          cudf::detail::pack_fused_for(
              input, stream, withTempMr(mr), kFusedForOptions));
#else
      VELOX_UNSUPPORTED(kFusedForUnavailable);
#endif
  }
  VELOX_UNREACHABLE();
}

std::vector<PackedExchangePayload> splitExchangePayloads(
    cudf::table_view input,
    std::span<const cudf::size_type> splits,
    ExchangeCompression compression,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  std::vector<PackedExchangePayload> payloads;
  payloads.reserve(splits.size() + 1);
  switch (compression) {
    case ExchangeCompression::kNone:
      for (auto& part :
           cudf::contiguous_split(input, splits, stream, withTempMr(mr))) {
        payloads.push_back(uncompressedPayload(std::move(part.data)));
      }
      return payloads;
    case ExchangeCompression::kCascaded: {
      auto parts = cudf::split(input, splits, stream);
      // cudf::split() returns one view of a table without rows.
      parts.resize(splits.size() + 1, input);
      for (const auto& part : parts) {
        payloads.push_back(packCascaded(part, stream, mr));
      }
      return payloads;
    }
    case ExchangeCompression::kFusedFor:
#if VELOX_UCX_HAS_FUSED_FOR
      for (auto& part : cudf::detail::contiguous_split_fused_for(
               input, splits, stream, withTempMr(mr), kFusedForOptions)) {
        payloads.push_back(fusedForPayload(std::move(part)));
      }
      return payloads;
#else
      VELOX_UNSUPPORTED(kFusedForUnavailable);
#endif
  }
  VELOX_UNREACHABLE();
}

std::unique_ptr<PackedTableWithStream> restoreExchangePayload(
    std::unique_ptr<std::vector<uint8_t>> metadata,
    std::unique_ptr<rmm::device_buffer> data,
    cuda::stream_ref stream,
    vector_size_t numRows) {
  VELOX_CHECK_NOT_NULL(data);
  auto envelope = unwrapExchangePayloadMetadata(std::move(metadata));
  switch (envelope.codec) {
    case ExchangePayloadCodec::kNone:
      return keepPacked(
          cudf::packed_columns(
              std::move(envelope.cudfMetadata), std::move(data)),
          stream,
          numRows);
    case ExchangePayloadCodec::kCascaded: {
      // Free the received data on `stream`, after materialize() has read it.
      data->set_stream(stream);
      auto table = cudf::experimental::materialize(
          {*envelope.cudfMetadata,
           {static_cast<const uint8_t*>(data->data()), data->size()}},
          stream,
          withTempMr(data->memory_resource()));
      return std::make_unique<PackedTableWithStream>(
          std::move(table), stream, envelope.logicalDataSize, numRows);
    }
    case ExchangePayloadCodec::kFusedFor:
#if VELOX_UCX_HAS_FUSED_FOR
    {
      const auto mr = data->memory_resource();
      return keepPacked(
          cudf::detail::decode_fused_for(
              {std::move(envelope.cudfMetadata),
               std::move(data),
               envelope.auxiliaryCount,
               envelope.logicalDataSize},
              stream,
              withTempMr(mr)),
          stream,
          numRows);
    }
#else
      VELOX_UNSUPPORTED(kFusedForUnavailable);
#endif
  }
  VELOX_UNREACHABLE();
}

} // namespace facebook::velox::ucx_exchange
