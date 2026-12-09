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

#pragma once

#include "velox/core/QueryConfig.h"
#include "velox/vector/TypeAliases.h"

#include <cudf/contiguous_split.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace facebook::velox::ucx_exchange {

struct PackedTableWithStream;

/// Compression applied to the tables an exchange output operator sends.
enum class ExchangeCompression {
  kNone,
  /// nvCOMP Cascaded through cuDF's prepared pack, which leaves the parts that
  /// do not compress well uncompressed.
  kCascaded,
  /// cuDF's fused frame-of-reference (FOR) encoding, which encodes while it
  /// packs or splits.
  kFusedFor,
};

/// A packed table ready to send, with the size it had before compression.
struct PackedExchangePayload {
  /// cuDF metadata and GPU data to send.
  std::unique_ptr<cudf::packed_columns> packed;
  /// Size of the packed GPU data before compression.
  std::size_t uncompressedSize{0};
};

/// Converts a configuration value to a compression mode. Throws a user error
/// for an unknown mode or when fused FOR is not available in this build.
ExchangeCompression parseExchangeCompression(std::string_view value);

/// Returns the compression mode `config` selects, or the process default.
ExchangeCompression exchangeCompression(const core::QueryConfig& config);

/// Packs `input` for sending. The payload is allocated from `mr`, temporary
/// memory from the temporary memory resource.
PackedExchangePayload packExchangePayload(
    cudf::table_view input,
    ExchangeCompression compression,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Splits `input` at `splits` and packs each part as packExchangePayload()
/// does, in order.
std::vector<PackedExchangePayload> splitExchangePayloads(
    cudf::table_view input,
    std::span<const cudf::size_type> splits,
    ExchangeCompression compression,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Restores a received payload on `stream`. `compression` is the mode of the
/// receiving query, which matches the producer's. The result keeps the
/// producer's row count, which a table without columns cannot report.
std::unique_ptr<PackedTableWithStream> restoreExchangePayload(
    std::unique_ptr<std::vector<uint8_t>> metadata,
    std::unique_ptr<rmm::device_buffer> data,
    ExchangeCompression compression,
    cuda::stream_ref stream,
    vector_size_t numRows);

} // namespace facebook::velox::ucx_exchange
