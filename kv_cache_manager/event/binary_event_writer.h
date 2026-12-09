#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "google/protobuf/io/zero_copy_stream.h"
#include "kv_cache_manager/protocol/protobuf/event_record.pb.h"

struct ZSTD_CCtx_s;
struct ZSTD_DCtx_s;

namespace kv_cache_manager {

// Protobuf ZeroCopyOutputStream backed by a continuous Zstd compression stream.
// Flush() emits a complete Zstd block via ZSTD_e_flush without resetting the
// sliding compression window, preserving high cross-event compression ratio
// while keeping already-flushed records readable after an unclean process exit.
class ZstdZeroCopyOutputStream : public google::protobuf::io::ZeroCopyOutputStream {
public:
    ZstdZeroCopyOutputStream(FILE *fp, ZSTD_CCtx_s *cctx);
    ~ZstdZeroCopyOutputStream() override = default;

    ZstdZeroCopyOutputStream(const ZstdZeroCopyOutputStream &) = delete;
    ZstdZeroCopyOutputStream &operator=(const ZstdZeroCopyOutputStream &) = delete;

    bool Next(void **data, int *size) override;
    void BackUp(int count) override;
    int64_t ByteCount() const override { return byte_count_; }

    // Flush buffered bytes to fp_ via ZSTD_e_flush (keeps history window).
    bool Flush();
    // Finalize the Zstd frame via ZSTD_e_end and fflush(fp_).
    bool Finish();

    uint64_t compressed_bytes_written() const { return compressed_bytes_written_; }
    bool has_error() const { return has_error_; }
    bool has_unflushed_data() const { return has_unflushed_data_ || in_pos_ > 0; }

private:
    bool CompressBuffered(int end_directive);

    FILE *fp_ = nullptr;
    ZSTD_CCtx_s *cctx_ = nullptr;
    std::vector<char> in_buf_;
    std::vector<char> out_buf_;
    size_t in_pos_ = 0;
    int64_t byte_count_ = 0;
    uint64_t compressed_bytes_written_ = 0;
    bool has_unflushed_data_ = false;
    bool has_error_ = false;
    bool finished_ = false;
};

// Protobuf ZeroCopyInputStream backed by Zstd streaming decompression.
// Gracefully stops at truncated EOF (e.g., after an unclean crash) while
// allowing all previously flushed records to be parsed.
class ZstdZeroCopyInputStream : public google::protobuf::io::ZeroCopyInputStream {
public:
    explicit ZstdZeroCopyInputStream(FILE *fp);
    ~ZstdZeroCopyInputStream() override;

    ZstdZeroCopyInputStream(const ZstdZeroCopyInputStream &) = delete;
    ZstdZeroCopyInputStream &operator=(const ZstdZeroCopyInputStream &) = delete;

    bool Next(const void **data, int *size) override;
    void BackUp(int count) override;
    bool Skip(int count) override;
    int64_t ByteCount() const override { return byte_count_; }

    bool truncated() const { return truncated_; }
    bool has_error() const { return has_error_; }

private:
    FILE *fp_ = nullptr;
    ZSTD_DCtx_s *dctx_ = nullptr;
    std::vector<char> in_buf_;
    std::vector<char> out_buf_;
    size_t in_pos_ = 0;
    size_t in_size_ = 0;
    size_t out_pos_ = 0;
    size_t out_size_ = 0;
    int64_t byte_count_ = 0;
    bool eof_ = false;
    bool in_frame_ = false;
    bool pending_output_ = false;
    bool truncated_ = false;
    bool has_error_ = false;
};

// Single-threaded rotating binary writer for length-delimited Protobuf EventRecord
// streams compressed with Zstd.
class RotatingBinaryEventWriter {
public:
    struct Options {
        std::string file_path = "logs/event_publisher.pb.zst";
        uint64_t max_file_size_bytes = 256ULL * 1024 * 1024;
        size_t max_keep_count = 20;
        int zstd_level = 1;
        uint64_t flush_threshold_bytes = 64ULL * 1024;
        uint64_t reopen_cooldown_ms = 5000;
    };

    RotatingBinaryEventWriter() = default;
    ~RotatingBinaryEventWriter();

    RotatingBinaryEventWriter(const RotatingBinaryEventWriter &) = delete;
    RotatingBinaryEventWriter &operator=(const RotatingBinaryEventWriter &) = delete;

    bool Init(const Options &options);
    bool Write(const proto::event::EventRecord &record);
    bool Flush();
    bool Close();

    const std::string &active_file_path() const { return options_.file_path; }
    uint64_t current_compressed_bytes() const { return stream_ ? stream_->compressed_bytes_written() : 0; }
    uint64_t total_records_written() const { return total_records_written_; }
    uint64_t rotation_count() const { return rotation_count_; }

    // Helper: read all complete EventRecords from a .pb.zst file (tolerates
    // crash-truncated tails; sets *truncated = true if the stream ended mid-frame).
    static bool ReadAllRecords(const std::string &file_path,
                               std::vector<proto::event::EventRecord> *records,
                               bool *truncated = nullptr);

private:
    bool OpenActiveFile();
    void AbortCurrentFile();
    bool TryRecover();
    bool RotateActiveFile();
    bool RotateExistingFileOnStartup();
    std::string BuildRotatedPath() const;
    void CleanupOldFiles() const;

    Options options_;
    ZSTD_CCtx_s *cctx_ = nullptr;
    FILE *fp_ = nullptr;
    std::unique_ptr<ZstdZeroCopyOutputStream> stream_;
    uint64_t unflushed_raw_bytes_ = 0;
    uint64_t total_records_written_ = 0;
    uint64_t rotation_count_ = 0;
    bool initialized_ = false;
    bool needs_reopen_ = false;
    std::chrono::steady_clock::time_point last_reopen_attempt_{};
};

} // namespace kv_cache_manager
