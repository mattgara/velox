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
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"

#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#if __has_include(<cudf/fused_for.hpp>)
#define VELOX_UCX_HAS_FUSED_FOR 1
#include <cudf/fused_for.hpp>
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
  // The exchange sends at most kMaxMetaBufSize bytes of metadata with a table,
  // and Cascaded describes every region and block there. Send a table whose
  // description would take more than half of that uncompressed.
  if (sizes.metadata_bytes > kMaxMetaBufSize / 2) {
    return uncompressedPayload(cudf::pack(input, stream, withTempMr(mr)));
  }
  auto data =
      std::make_unique<rmm::device_buffer>(sizes.payload_bytes, stream, mr);
  auto result = cudf::experimental::pack_into(
      plan, {static_cast<uint8_t*>(data->data()), data->size()}, tempMrs());
  // The planned size is an upper bound for compressed output. The exchange
  // queues the payload until it is sent, so release the unused capacity.
  data->resize(result.payload_bytes, stream);
  data->shrink_to_fit(stream);
  return {
      std::make_unique<cudf::packed_columns>(
          std::make_unique<std::vector<uint8_t>>(std::move(result.metadata)),
          std::move(data)),
      sizes.uncompressed_payload_bytes};
}

// Keeps uncompressed packed columns as they are; the table views their buffer.
std::unique_ptr<cudf::packed_table> keepPacked(cudf::packed_columns packed) {
  cudf::table_view view;
  try {
    view = cudf::experimental::unpack_view(
        {*packed.metadata,
         {static_cast<const uint8_t*>(packed.gpu_data->data()),
          packed.gpu_data->size()}});
  } catch (const std::invalid_argument&) {
    // unpack_view() rejects compressed data, which only Cascaded sends here.
    VELOX_USER_FAIL(
        "Workers receiving Cascaded exchange data must use cascaded "
        "compression: {}",
        cudf_velox::CudfConfig::kUcxExchangeCompression);
  }
  return std::make_unique<cudf::packed_table>(
      cudf::packed_table{view, std::move(packed)});
}

#if VELOX_UCX_HAS_FUSED_FOR
PackedExchangePayload fusedForPayload(cudf::packed_columns packed) {
  const auto decodedSize =
      cudf::experimental::get_fused_for_info(*packed.metadata).decoded_size;
  return {
      std::make_unique<cudf::packed_columns>(std::move(packed)), decodedSize};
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
  if (value == "fused-for") {
    VELOX_USER_CHECK(VELOX_UCX_HAS_FUSED_FOR, kFusedForUnavailable);
    return ExchangeCompression::kFusedFor;
  }
  VELOX_USER_FAIL(
      "Unsupported cuDF exchange compression, expected none, cascaded or "
      "fused-for: {}",
      value);
}

ExchangeCompression exchangeCompression(const core::QueryConfig& config) {
  return parseExchangeCompression(config.get<std::string>(
      cudf_velox::CudfConfig::kUcxExchangeCompression,
      cudf_velox::CudfConfig::getInstance().exchangeCompression));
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
          cudf::experimental::pack_fused_for(
              input, {}, stream, withTempMr(mr)));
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
        payloads.push_back(
            part.num_rows() == 0 ? PackedExchangePayload{}
                                 : packCascaded(part, stream, mr));
      }
      return payloads;
    }
    case ExchangeCompression::kFusedFor:
#if VELOX_UCX_HAS_FUSED_FOR
      for (auto& part : cudf::experimental::contiguous_split_fused_for(
               input, splits, {}, stream, withTempMr(mr))) {
        payloads.push_back(fusedForPayload(std::move(part)));
      }
      return payloads;
#else
      VELOX_UNSUPPORTED(kFusedForUnavailable);
#endif
  }
  VELOX_UNREACHABLE();
}

RestoredTable restoreExchangePayload(
    cudf::packed_columns packed,
    ExchangeCompression compression,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
#if VELOX_UCX_HAS_FUSED_FOR
  if (cudf::experimental::is_fused_for(*packed.metadata)) {
    return keepPacked(
        cudf::experimental::decode_fused_for(
            std::move(packed), stream, withTempMr(mr)));
  }
#endif
  if (compression == ExchangeCompression::kCascaded) {
    // materialize() reads Cascaded and uncompressed data alike. Free the
    // received data on `stream`, after materialize() has read it.
    packed.gpu_data->set_stream(stream);
    return cudf::experimental::materialize(
        {*packed.metadata,
         {static_cast<const uint8_t*>(packed.gpu_data->data()),
          packed.gpu_data->size()}},
        stream,
        withTempMr(mr));
  }
  return keepPacked(std::move(packed));
}

} // namespace facebook::velox::ucx_exchange
