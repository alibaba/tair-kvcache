#include "kv_cache_manager/event/binary_event_writer.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <zstd.h>

#include "google/protobuf/util/delimited_message_util.h"
#include "kv_cache_manager/common/logger.h"

namespace kv_cache_manager {

namespace {

std::string FormatCurrentTimestamp() {
    const std::time_t now_c = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm_buf{};
    if (!localtime_r(&now_c, &tm_buf)) {
        return std::to_string(now_c);
    }
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d%H%M%S");
    return oss.str();
}

} // namespace

ZstdZeroCopyOutputStream::ZstdZeroCopyOutputStream(FILE *fp, ZSTD_CCtx_s *cctx)
    : fp_(fp), cctx_(cctx), in_buf_(ZSTD_CStreamInSize()), out_buf_(ZSTD_CStreamOutSize()) {}

bool ZstdZeroCopyOutputStream::Next(void **data, int *size) {
    if (has_error_ || finished_ || !fp_ || !cctx_) {
        return false;
    }
    if (in_pos_ == in_buf_.size()) {
        if (!CompressBuffered(ZSTD_e_continue)) {
            return false;
        }
    }
    *data = in_buf_.data() + in_pos_;
    const int avail = static_cast<int>(in_buf_.size() - in_pos_);
    *size = avail;
    in_pos_ = in_buf_.size();
    byte_count_ += avail;
    return true;
}

void ZstdZeroCopyOutputStream::BackUp(int count) {
    if (count <= 0) {
        return;
    }
    const size_t back = std::min(static_cast<size_t>(count), in_pos_);
    in_pos_ -= back;
    byte_count_ -= static_cast<int64_t>(back);
}

bool ZstdZeroCopyOutputStream::CompressBuffered(int end_directive) {
    if (has_error_ || !fp_ || !cctx_) {
        return false;
    }
    ZSTD_inBuffer input = {in_buf_.data(), in_pos_, 0};
    const ZSTD_EndDirective directive = static_cast<ZSTD_EndDirective>(end_directive);
    bool finished = false;
    while (!finished) {
        ZSTD_outBuffer output = {out_buf_.data(), out_buf_.size(), 0};
        const size_t remaining = ZSTD_compressStream2(cctx_, &output, &input, directive);
        if (ZSTD_isError(remaining)) {
            KVCM_LOG_ERROR("ZSTD_compressStream2 failed: %s", ZSTD_getErrorName(remaining));
            has_error_ = true;
            return false;
        }
        if (output.pos > 0) {
            const size_t written = std::fwrite(out_buf_.data(), 1, output.pos, fp_);
            if (written != output.pos) {
                KVCM_LOG_ERROR("fwrite compressed event bytes failed: expected=%zu written=%zu", output.pos, written);
                has_error_ = true;
                return false;
            }
            compressed_bytes_written_ += written;
        }
        if (directive == ZSTD_e_continue) {
            finished = (input.pos == input.size);
        } else {
            finished = (remaining == 0) && (input.pos == input.size);
        }
    }
    if (in_pos_ > 0 && directive == ZSTD_e_continue) {
        has_unflushed_data_ = true;
    }
    in_pos_ = 0;
    return true;
}

bool ZstdZeroCopyOutputStream::Flush() {
    if (has_error_ || finished_ || !fp_ || !cctx_) {
        return false;
    }
    if (!has_unflushed_data()) {
        return true;
    }
    if (!CompressBuffered(ZSTD_e_flush)) {
        return false;
    }
    if (std::fflush(fp_) != 0) {
        KVCM_LOG_ERROR("fflush binary event file failed");
        has_error_ = true;
        return false;
    }
    has_unflushed_data_ = false;
    return true;
}

bool ZstdZeroCopyOutputStream::Finish() {
    if (finished_) {
        return !has_error_;
    }
    if (has_error_ || !fp_ || !cctx_) {
        finished_ = true;
        return false;
    }
    const bool ok = CompressBuffered(ZSTD_e_end);
    finished_ = true;
    has_unflushed_data_ = false;
    if (!ok) {
        return false;
    }
    if (std::fflush(fp_) != 0) {
        KVCM_LOG_ERROR("fflush binary event file on finish failed");
        has_error_ = true;
        return false;
    }
    return true;
}

ZstdZeroCopyInputStream::ZstdZeroCopyInputStream(FILE *fp)
    : fp_(fp)
    , dctx_(ZSTD_createDCtx())
    , in_buf_(ZSTD_DStreamInSize())
    , out_buf_(ZSTD_DStreamOutSize())
    , has_error_(!dctx_) {}

ZstdZeroCopyInputStream::~ZstdZeroCopyInputStream() {
    if (dctx_) {
        const size_t ret = ZSTD_freeDCtx(dctx_);
        if (ZSTD_isError(ret)) {
            KVCM_LOG_WARN("Failed to release Zstd decompression context: %s", ZSTD_getErrorName(ret));
        }
    }
}

bool ZstdZeroCopyInputStream::Next(const void **data, int *size) {
    if (has_error_ || !fp_ || !dctx_) {
        return false;
    }
    // Serve any backed-up output bytes first.
    if (out_pos_ < out_size_) {
        *data = out_buf_.data() + out_pos_;
        const int avail = static_cast<int>(out_size_ - out_pos_);
        *size = avail;
        out_pos_ = out_size_;
        byte_count_ += avail;
        return true;
    }

    while (true) {
        if (!pending_output_ && in_pos_ == in_size_) {
            if (eof_) {
                if (in_frame_) {
                    truncated_ = true;
                }
                return false;
            }
            in_size_ = std::fread(in_buf_.data(), 1, in_buf_.size(), fp_);
            in_pos_ = 0;
            if (in_size_ == 0) {
                if (std::ferror(fp_)) {
                    has_error_ = true;
                    return false;
                }
                eof_ = true;
                if (in_frame_) {
                    truncated_ = true;
                }
                return false;
            }
        }

        ZSTD_inBuffer input = {in_buf_.data(), in_size_, in_pos_};
        ZSTD_outBuffer output = {out_buf_.data(), out_buf_.size(), 0};
        const size_t ret = ZSTD_decompressStream(dctx_, &output, &input);
        if (ZSTD_isError(ret)) {
            has_error_ = true;
            return false;
        }
        in_pos_ = input.pos;
        in_frame_ = (ret != 0);
        pending_output_ = (output.pos == output.size);

        if (output.pos > 0) {
            out_size_ = output.pos;
            out_pos_ = out_size_;
            *data = out_buf_.data();
            *size = static_cast<int>(out_size_);
            byte_count_ += static_cast<int64_t>(out_size_);
            return true;
        }
    }
}

void ZstdZeroCopyInputStream::BackUp(int count) {
    if (count <= 0) {
        return;
    }
    const size_t back = std::min(static_cast<size_t>(count), out_pos_);
    out_pos_ -= back;
    byte_count_ -= static_cast<int64_t>(back);
}

bool ZstdZeroCopyInputStream::Skip(int count) {
    int remaining = count;
    while (remaining > 0) {
        const void *data = nullptr;
        int size = 0;
        if (!Next(&data, &size)) {
            return false;
        }
        if (size > remaining) {
            BackUp(size - remaining);
            remaining = 0;
        } else {
            remaining -= size;
        }
    }
    return true;
}

RotatingBinaryEventWriter::~RotatingBinaryEventWriter() {
    if (!Close()) {
        KVCM_LOG_WARN("Failed to close binary event file %s", options_.file_path.c_str());
    }
}

bool RotatingBinaryEventWriter::Init(const Options &options) {
    if (initialized_) {
        return true;
    }
    if (options.file_path.empty() || options.max_file_size_bytes == 0 || options.max_keep_count == 0) {
        KVCM_LOG_ERROR("Invalid RotatingBinaryEventWriter options: file_path=%s max_file_size=%llu max_keep=%zu",
                       options.file_path.c_str(),
                       static_cast<unsigned long long>(options.max_file_size_bytes),
                       options.max_keep_count);
        return false;
    }
    options_ = options;

    cctx_ = ZSTD_createCCtx();
    if (!cctx_) {
        KVCM_LOG_ERROR("Failed to create ZSTD_CCtx");
        return false;
    }
    const size_t set_ret = ZSTD_CCtx_setParameter(cctx_, ZSTD_c_compressionLevel, options_.zstd_level);
    if (ZSTD_isError(set_ret)) {
        KVCM_LOG_ERROR("Failed to set Zstd compression level %d: %s", options_.zstd_level, ZSTD_getErrorName(set_ret));
    } else if (RotateExistingFileOnStartup() && OpenActiveFile()) {
        initialized_ = true;
        return true;
    }
    if (!Close()) {
        KVCM_LOG_WARN("Failed to clean up binary event writer for %s", options_.file_path.c_str());
    }
    return false;
}

bool RotatingBinaryEventWriter::RotateExistingFileOnStartup() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path active(options_.file_path);
    const bool exists = fs::exists(active, ec);
    if (ec) {
        KVCM_LOG_ERROR("Failed to inspect binary event file %s: %s", active.c_str(), ec.message().c_str());
        return false;
    }
    if (!exists) {
        return true;
    }
    const std::uintmax_t existing_size = fs::file_size(active, ec);
    if (ec) {
        KVCM_LOG_ERROR("Failed to read binary event file size %s: %s", active.c_str(), ec.message().c_str());
        return false;
    }
    if (existing_size == 0) {
        return true;
    }
    const std::string rotated = BuildRotatedPath();
    if (rotated.empty()) {
        return false;
    }
    fs::rename(active, rotated, ec);
    if (ec) {
        KVCM_LOG_ERROR("Failed to rotate pre-existing binary event file %s -> %s: %s",
                       active.c_str(),
                       rotated.c_str(),
                       ec.message().c_str());
        return false;
    }
    CleanupOldFiles();
    return true;
}

bool RotatingBinaryEventWriter::OpenActiveFile() {
    namespace fs = std::filesystem;
    const fs::path active(options_.file_path);
    if (active.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(active.parent_path(), ec);
        if (ec) {
            KVCM_LOG_ERROR("Failed to create directory %s: %s", active.parent_path().c_str(), ec.message().c_str());
            return false;
        }
    }

    const size_t reset_ret = ZSTD_CCtx_reset(cctx_, ZSTD_reset_session_only);
    if (ZSTD_isError(reset_ret)) {
        KVCM_LOG_ERROR("Failed to reset ZSTD_CCtx: %s", ZSTD_getErrorName(reset_ret));
        return false;
    }
    fp_ = std::fopen(options_.file_path.c_str(), "wb");
    if (!fp_) {
        KVCM_LOG_ERROR("Failed to open binary event file %s for writing", options_.file_path.c_str());
        return false;
    }
    stream_ = std::make_unique<ZstdZeroCopyOutputStream>(fp_, cctx_);
    unflushed_raw_bytes_ = 0;
    return true;
}

void RotatingBinaryEventWriter::AbortCurrentFile() {
    stream_.reset();
    if (fp_) {
        if (std::fclose(fp_) != 0) {
            KVCM_LOG_WARN("Failed to close damaged binary event file %s", options_.file_path.c_str());
        }
        fp_ = nullptr;
    }
    unflushed_raw_bytes_ = 0;
    needs_reopen_ = true;
    last_reopen_attempt_ = std::chrono::steady_clock::now();
}

bool RotatingBinaryEventWriter::TryRecover() {
    const auto now = std::chrono::steady_clock::now();
    const int64_t elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last_reopen_attempt_).count();
    if (elapsed_ms < static_cast<int64_t>(options_.reopen_cooldown_ms)) {
        return false;
    }
    last_reopen_attempt_ = now;
    if (!RotateExistingFileOnStartup()) {
        return false;
    }
    if (!OpenActiveFile()) {
        return false;
    }
    needs_reopen_ = false;
    KVCM_LOG_INFO("Recovered RotatingBinaryEventWriter for path %s", options_.file_path.c_str());
    return true;
}

bool RotatingBinaryEventWriter::Write(const proto::event::EventRecord &record) {
    if (!initialized_) {
        return false;
    }
    if ((needs_reopen_ || !stream_) && !TryRecover()) {
        return false;
    }
    if (!stream_) {
        return false;
    }
    const int64_t before_raw = stream_->ByteCount();
    if (!google::protobuf::util::SerializeDelimitedToZeroCopyStream(record, stream_.get())) {
        KVCM_LOG_WARN("Failed to serialize EventRecord to %s; closing broken stream for delayed reopen",
                      options_.file_path.c_str());
        AbortCurrentFile();
        return false;
    }
    const int64_t delta_raw = stream_->ByteCount() - before_raw;
    if (delta_raw > 0) {
        unflushed_raw_bytes_ += static_cast<uint64_t>(delta_raw);
    }
    ++total_records_written_;

    if (unflushed_raw_bytes_ >= options_.flush_threshold_bytes) {
        if (!Flush()) {
            return false;
        }
    }

    if (stream_ && stream_->compressed_bytes_written() >= options_.max_file_size_bytes) {
        return RotateActiveFile();
    }
    return true;
}

bool RotatingBinaryEventWriter::Flush() {
    if (!initialized_ || needs_reopen_ || !stream_) {
        return false;
    }
    const bool ok = stream_->Flush();
    if (ok) {
        unflushed_raw_bytes_ = 0;
    } else {
        KVCM_LOG_WARN("Failed to flush binary event file %s; closing broken stream for delayed reopen",
                      options_.file_path.c_str());
        AbortCurrentFile();
    }
    return ok;
}

bool RotatingBinaryEventWriter::RotateActiveFile() {
    if (!FinishActiveFile()) {
        KVCM_LOG_ERROR("Failed to finish binary event file %s before rotation", options_.file_path.c_str());
        AbortCurrentFile();
        return false;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string rotated = BuildRotatedPath();
    if (rotated.empty()) {
        AbortCurrentFile();
        return false;
    }
    fs::rename(options_.file_path, rotated, ec);
    if (ec) {
        KVCM_LOG_ERROR("Failed to rename rotated binary event file %s -> %s: %s; entering delayed reopen recovery",
                       options_.file_path.c_str(),
                       rotated.c_str(),
                       ec.message().c_str());
        AbortCurrentFile();
        return false;
    }
    ++rotation_count_;
    CleanupOldFiles();
    if (!OpenActiveFile()) {
        KVCM_LOG_ERROR("Failed to open new binary event file %s after rotation; entering delayed reopen recovery",
                       options_.file_path.c_str());
        AbortCurrentFile();
        return false;
    }
    return true;
}

std::string RotatingBinaryEventWriter::BuildRotatedPath() const {
    namespace fs = std::filesystem;
    const std::string base = options_.file_path + "." + FormatCurrentTimestamp();
    std::error_code ec;
    std::string path = base;
    for (int seq = 0; seq <= 10000; ++seq) {
        if (seq == 10000) {
            path = base + ".overflow";
        } else if (seq > 0) {
            std::ostringstream oss;
            oss << base << "." << std::setw(4) << std::setfill('0') << seq;
            path = oss.str();
        }
        const bool exists = fs::exists(path, ec);
        if (ec) {
            KVCM_LOG_ERROR("Failed to inspect rotated binary event path %s: %s", path.c_str(), ec.message().c_str());
            return {};
        }
        if (!exists) {
            return path;
        }
    }
    KVCM_LOG_ERROR("Exhausted binary event rotation names for %s", base.c_str());
    return {};
}

void RotatingBinaryEventWriter::CleanupOldFiles() const {
    namespace fs = std::filesystem;
    const fs::path active(options_.file_path);
    const fs::path dir = active.has_parent_path() ? active.parent_path() : fs::path(".");
    const std::string prefix = active.filename().string() + ".";

    std::error_code ec;
    std::vector<fs::path> rotated_files;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const bool regular_file = it->is_regular_file(ec);
        if (ec) {
            break;
        }
        if (!regular_file) {
            continue;
        }
        const std::string name = it->path().filename().string();
        if (name.size() > prefix.size() && name.compare(0, prefix.size(), prefix) == 0) {
            rotated_files.push_back(it->path());
        }
    }
    if (ec) {
        KVCM_LOG_WARN("Failed to list rotated binary event files in %s: %s", dir.c_str(), ec.message().c_str());
        return;
    }

    // Reserve 1 slot for the active file so total files (active + rotated) <= max_keep_count.
    const size_t max_rotated = options_.max_keep_count > 1 ? options_.max_keep_count - 1 : 0;
    if (rotated_files.size() <= max_rotated) {
        return;
    }
    std::sort(rotated_files.begin(), rotated_files.end());
    const size_t to_remove = rotated_files.size() - max_rotated;
    for (size_t i = 0; i < to_remove; ++i) {
        std::error_code rm_ec;
        fs::remove(rotated_files[i], rm_ec);
        if (rm_ec) {
            KVCM_LOG_WARN(
                "Failed to remove expired binary event file %s: %s", rotated_files[i].c_str(), rm_ec.message().c_str());
        }
    }
}

bool RotatingBinaryEventWriter::FinishActiveFile() {
    bool ok = true;
    if (stream_) {
        ok = stream_->Finish();
        stream_.reset();
    }
    if (fp_) {
        if (std::fclose(fp_) != 0) {
            ok = false;
        }
        fp_ = nullptr;
    }
    return ok;
}

bool RotatingBinaryEventWriter::Close() {
    bool ok = FinishActiveFile() && !needs_reopen_;
    if (cctx_) {
        const size_t ret = ZSTD_freeCCtx(cctx_);
        if (ZSTD_isError(ret)) {
            KVCM_LOG_WARN("Failed to release Zstd compression context: %s", ZSTD_getErrorName(ret));
            ok = false;
        }
        cctx_ = nullptr;
    }
    initialized_ = false;
    needs_reopen_ = false;
    return ok;
}

bool RotatingBinaryEventWriter::ReadAllRecords(const std::string &file_path,
                                               std::vector<proto::event::EventRecord> *records,
                                               bool *truncated) {
    if (!records) {
        return false;
    }
    records->clear();
    if (truncated) {
        *truncated = false;
    }
    FILE *fp = std::fopen(file_path.c_str(), "rb");
    if (!fp) {
        return false;
    }
    ZstdZeroCopyInputStream zstd_in(fp);
    bool is_truncated = false;
    while (true) {
        proto::event::EventRecord record;
        bool clean_eof = false;
        const bool ok = google::protobuf::util::ParseDelimitedFromZeroCopyStream(&record, &zstd_in, &clean_eof);
        if (!ok) {
            if (!clean_eof) {
                is_truncated = true;
            }
            break;
        }
        records->push_back(std::move(record));
    }
    if (zstd_in.truncated()) {
        is_truncated = true;
    }
    if (is_truncated) {
        KVCM_LOG_WARN(
            "Truncated binary event file %s; recovered %zu complete records", file_path.c_str(), records->size());
        if (truncated) {
            *truncated = true;
        }
    }
    return std::fclose(fp) == 0 && !zstd_in.has_error();
}

} // namespace kv_cache_manager
