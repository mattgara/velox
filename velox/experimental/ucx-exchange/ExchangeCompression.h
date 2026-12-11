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

#include <cudf/contiguous_split.hpp>
#include <cudf/table/table.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace facebook::velox::ucx_exchange {

/// Compression applied to the tables an exchange output operator sends.
enum class ExchangeCompression {
  kNone,
  /// nvCOMP Cascaded through cuDF's prepared pack, which leaves the parts that
  /// do not compress well uncompressed.
  kCascaded,
  /// cuDF's fused frame-of-reference (FOR) encoding, which bitpacks each tile's
  /// values as offsets from its minimum while it packs or splits.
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
/// does, in order. Cascaded leaves a part without rows, which is not sent,
/// without a payload.
std::vector<PackedExchangePayload> splitExchangePayloads(
    cudf::table_view input,
    std::span<const cudf::size_type> splits,
    ExchangeCompression compression,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// A restored table: packed columns kept as received or as fused FOR decoding
/// produced them, or an owning table that Cascaded decompression produced.
using RestoredTable = std::
    variant<std::unique_ptr<cudf::packed_table>, std::unique_ptr<cudf::table>>;

/// Restores received packed columns on `stream`, allocating decoded data from
/// `mr`. `compression` is the mode of the receiving query. cuDF identifies
/// fused FOR metadata but offers no test for Cascaded metadata, so every worker
/// of a query must use the same mode. Throws a user error when Cascaded data
/// reaches a receiver with another mode.
RestoredTable restoreExchangePayload(
    cudf::packed_columns packed,
    ExchangeCompression compression,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

} // namespace facebook::velox::ucx_exchange
