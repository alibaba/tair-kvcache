#include <cstdint>
#include <string_view>

#include "kv_cache_manager/common/standard_uri.h"
#include "kv_cache_manager/common/unittest.h"

namespace kv_cache_manager {

class StandardUriTest : public TESTBASE {
public:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(StandardUriTest, TestSimple) {
    {
        std::string redis_uri_str = "redis://user:pw@127.0.0.1:6379/abc/def?retry_count=2&timeout_ms=2000";
        StandardUri redis_uri = StandardUri::FromUri(redis_uri_str);
        ASSERT_EQ("redis", redis_uri.GetProtocol());
        ASSERT_EQ("user:pw", redis_uri.GetUserInfo());
        ASSERT_EQ("127.0.0.1", redis_uri.GetHostName());
        ASSERT_EQ(6379, redis_uri.GetPort());
        ASSERT_EQ("/abc/def", redis_uri.GetPath());
        ASSERT_EQ("2", redis_uri.GetParam("retry_count"));
        ASSERT_EQ("2000", redis_uri.GetParam("timeout_ms"));
    }
    {
        std::string redis_uri_str = "redis://127.0.0.1:6379/";
        StandardUri redis_uri = StandardUri::FromUri(redis_uri_str);
        ASSERT_EQ("redis", redis_uri.GetProtocol());
        ASSERT_EQ("", redis_uri.GetUserInfo());
        ASSERT_EQ("127.0.0.1", redis_uri.GetHostName());
        ASSERT_EQ(6379, redis_uri.GetPort());
        ASSERT_EQ("/", redis_uri.GetPath());
        ASSERT_EQ("", redis_uri.GetParam("retry_count"));
        ASSERT_EQ("", redis_uri.GetParam("timeout_ms"));
    }
    {
        std::string local_uri_str = "file:///tmp/kvcm";
        StandardUri local_uri = StandardUri::FromUri(local_uri_str);
        ASSERT_EQ("file", local_uri.GetProtocol());
        ASSERT_EQ("", local_uri.GetUserInfo());
        ASSERT_EQ("", local_uri.GetHostName());
        ASSERT_EQ(0, local_uri.GetPort());
        ASSERT_EQ("/tmp/kvcm", local_uri.GetPath());
    }
}

TEST_F(StandardUriTest, TestFileUri) {
    {
        // 带完整路径和查询参数的file URI，路径应包含文件名
        std::string uri = "file://nfs_01/tmp/test1/test.txt?offset=1&length=2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("nfs_01", data_storage_uri.GetHostName());
        ASSERT_EQ("/tmp/test1/test.txt", data_storage_uri.GetPath());
        ASSERT_EQ("1", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("2", data_storage_uri.GetParam("length"));

        data_storage_uri.SetParam("new_param", "v1");
        auto out_uri = data_storage_uri.ToUriString();
        StandardUri reparsed = StandardUri::FromUri(out_uri);
        ASSERT_TRUE(reparsed.Valid());
        ASSERT_EQ("nfs_01", reparsed.GetHostName());
        ASSERT_EQ("/tmp/test1/test.txt", reparsed.GetPath());
        ASSERT_EQ("1", reparsed.GetParam("offset"));
        ASSERT_EQ("2", reparsed.GetParam("length"));
        ASSERT_EQ("v1", reparsed.GetParam("new_param"));
    }

    {
        // 空host且无路径，仅有参数部分
        std::string uri = "file://?offset=1&length=2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("", data_storage_uri.GetHostName());
        ASSERT_EQ("", data_storage_uri.GetPath());
        ASSERT_EQ("1", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("2", data_storage_uri.GetParam("length"));

        auto out_uri = data_storage_uri.ToUriString();
        StandardUri reparsed = StandardUri::FromUri(out_uri);
        ASSERT_TRUE(reparsed.Valid());
        ASSERT_EQ("", reparsed.GetHostName());
        ASSERT_EQ("", reparsed.GetPath());
        ASSERT_EQ("1", reparsed.GetParam("offset"));
        ASSERT_EQ("2", reparsed.GetParam("length"));
    }

    {
        // 空host，根路径为"/"，带参数
        std::string uri = "file:///?offset=1&length=2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("", data_storage_uri.GetHostName());
        ASSERT_EQ("/", data_storage_uri.GetPath());
        ASSERT_EQ("1", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("2", data_storage_uri.GetParam("length"));

        auto out_uri = data_storage_uri.ToUriString();
        StandardUri reparsed = StandardUri::FromUri(out_uri);
        ASSERT_TRUE(reparsed.Valid());
        ASSERT_EQ("", reparsed.GetHostName());
        ASSERT_EQ("/", reparsed.GetPath());
        ASSERT_EQ("1", reparsed.GetParam("offset"));
        ASSERT_EQ("2", reparsed.GetParam("length"));
    }

    {
        // 仅根路径且无参数
        std::string uri = "file:///";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("", data_storage_uri.GetHostName());
        ASSERT_EQ("/", data_storage_uri.GetPath());
        ASSERT_EQ("", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("", data_storage_uri.GetParam("length"));
    }

    {
        // 空host，无参数，带路径和文件名
        std::string uri = "file:///tmp/test.txt";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("", data_storage_uri.GetHostName());
        ASSERT_EQ("/tmp/test.txt", data_storage_uri.GetPath());
        ASSERT_EQ("", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("", data_storage_uri.GetParam("length"));

        auto out_uri = data_storage_uri.ToUriString();
        StandardUri reparsed = StandardUri::FromUri(out_uri);
        ASSERT_TRUE(reparsed.Valid());
        ASSERT_EQ("", reparsed.GetHostName());
        ASSERT_EQ("/tmp/test.txt", reparsed.GetPath());
        ASSERT_EQ("", reparsed.GetParam("offset"));
        ASSERT_EQ("", reparsed.GetParam("length"));
    }

    {
        // 有host，无参数，有路径和文件名
        std::string uri = "file://worker01/tmp/test.txt";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("worker01", data_storage_uri.GetHostName());
        ASSERT_EQ("/tmp/test.txt", data_storage_uri.GetPath());
        ASSERT_EQ("", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("", data_storage_uri.GetParam("length"));
    }

    {
        // 有host，带路径和参数
        std::string uri = "file://worker01/tmp/test.txt?offset=1&length=2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("worker01", data_storage_uri.GetHostName());
        ASSERT_EQ("/tmp/test.txt", data_storage_uri.GetPath());
        ASSERT_EQ("1", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("2", data_storage_uri.GetParam("length"));
    }

    {
        // 有host，无路径，有参数
        std::string uri = "file://worker01?offset=1&length=2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("worker01", data_storage_uri.GetHostName());
        ASSERT_EQ("", data_storage_uri.GetPath());
        ASSERT_EQ("1", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("2", data_storage_uri.GetParam("length"));
    }

    {
        // 空host，无路径，有参数
        std::string uri = "file://?offset=1&length=2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("", data_storage_uri.GetHostName());
        ASSERT_EQ("", data_storage_uri.GetPath());
        ASSERT_EQ("1", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("2", data_storage_uri.GetParam("length"));
    }

    {
        // 空host，路径为"//"，无参数
        std::string uri = "file://///";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("", data_storage_uri.GetHostName());
        ASSERT_EQ("///", data_storage_uri.GetPath());
        ASSERT_EQ("", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("", data_storage_uri.GetParam("length"));
    }

    {
        // 空host，路径为"///"，带参数，参数值验证不对应应是对应的值
        std::string uri = "file://///?offset=100&length=2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("", data_storage_uri.GetHostName());
        ASSERT_EQ("///", data_storage_uri.GetPath());
        ASSERT_EQ("100", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("2", data_storage_uri.GetParam("length"));
    }

    // 非法协议格式，缺少 "://"
    {
        std::string uri = "file/tmp/test.txt";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_FALSE(data_storage_uri.Valid());
    }

    // 纯协议部分无host/path/query
    {
        std::string uri = "file://";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("", data_storage_uri.GetHostName());
        ASSERT_EQ("", data_storage_uri.GetPath());
    }

    // 有host但末尾带斜杠，无路径
    {
        std::string uri = "file://worker01/";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("worker01", data_storage_uri.GetHostName());
        ASSERT_EQ("/", data_storage_uri.GetPath());
    }

    // query只有键，没有值
    {
        std::string uri = "file://nfs_01/tmp/test.txt?offset&length=";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("nfs_01", data_storage_uri.GetHostName());
        ASSERT_EQ("/tmp/test.txt", data_storage_uri.GetPath());
        ASSERT_EQ("", data_storage_uri.GetParam("offset"));
        ASSERT_EQ("", data_storage_uri.GetParam("length"));
    }

    // 测试 ToUriString 反解回来的字符串包含所有部分
    {
        std::string uri = "file://host/tmp/path/file.txt?param1=val1&param2=val2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        ASSERT_EQ("host", data_storage_uri.GetHostName());
        ASSERT_EQ("/tmp/path/file.txt", data_storage_uri.GetPath());

        data_storage_uri.SetParam("newparam", "newval");
        std::string new_uri = data_storage_uri.ToUriString();
        // 检查拼接字符串包含新增参数和已有参数
        ASSERT_NE(std::string::npos, new_uri.find("newparam=newval"));
        ASSERT_NE(std::string::npos, new_uri.find("param1=val1"));
        ASSERT_NE(std::string::npos, new_uri.find("param2=val2"));
    }

    // 测试无参数时 ToUriString 不添加 '?'
    {
        std::string uri = "file://host/tmp/file";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        std::string out_uri = data_storage_uri.ToUriString();
        ASSERT_EQ(out_uri.find('?'), std::string::npos);
    }

    // 多次设置和获取参数
    {
        StandardUri d;
        d.SetProtocol("file");
        d.SetHostName("nfs_01");
        d.SetPath("/tmp/test.txt");
        d.SetParam("key1", "value1");
        d.SetParam("key2", "value2");
        ASSERT_EQ("value1", d.GetParam("key1"));
        ASSERT_EQ("value2", d.GetParam("key2"));
        ASSERT_EQ("", d.GetParam("nosuchkey"));
        d.SetParam("key1", "newvalue");
        ASSERT_EQ("newvalue", d.GetParam("key1"));

        auto out_uri = d.ToUriString();
        ASSERT_EQ("file://nfs_01/tmp/test.txt?key1=newvalue&key2=value2", out_uri);

        d.SetProtocol("");
        out_uri = d.ToUriString();
        ASSERT_EQ("", out_uri);

        d.SetProtocol("file");
        d.SetPath("");
        out_uri = d.ToUriString();
        ASSERT_EQ("file://nfs_01?key1=newvalue&key2=value2", out_uri);
    }

    // 参数值包含特殊字符，需要正确编码（测试ToUriString不会破坏参数结构）
    {
        std::string uri = "file://host/tmp/file.txt?param=hello world&another=1&2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        std::string out_uri = data_storage_uri.ToUriString();

        // 这里假设不自动编码，只验证原始字符串中包含参数键和值
        ASSERT_NE(out_uri.find("param=hello world"), std::string::npos);
        ASSERT_NE(out_uri.find("another=1"), std::string::npos);
    }

    // 空path，有参数，ToUriString拼接验证
    {
        std::string uri = "file://host?param1=val1";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        std::string out_uri = data_storage_uri.ToUriString();
        ASSERT_NE(out_uri.find("file://host?param1=val1"), std::string::npos);
    }

    // 多个参数中含空值和无值参数，ToUriString拼接正确性
    {
        std::string uri = "file://host/tmp/file?param1=&param2&param3=val3";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());

        std::string out_uri = data_storage_uri.ToUriString();
        ASSERT_NE(out_uri.find("param1="), std::string::npos);
        ASSERT_NE(out_uri.find("param2="), std::string::npos); // param2无值同样会以 param2= 拼出
        ASSERT_NE(out_uri.find("param3=val3"), std::string::npos);
    }

    // 参数值包含特殊字符，ToUriString拼接后再解析，验证参数完整性
    {
        std::string uri = "file://host/tmp/file.txt?param=hello world&another=1&2";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        std::string out_uri = data_storage_uri.ToUriString();

        // 重新解析拼接结果
        StandardUri reparsed = StandardUri::FromUri(out_uri);
        ASSERT_TRUE(reparsed.Valid());
        ASSERT_EQ("host", reparsed.GetHostName());
        ASSERT_EQ("/tmp/file.txt", reparsed.GetPath());
        ASSERT_EQ("hello world", reparsed.GetParam("param"));
        ASSERT_EQ("1", reparsed.GetParam("another"));
        ASSERT_EQ("", reparsed.GetParam("2"));
    }

    // 空path，有参数，ToUriString拼接再解析校验
    {
        std::string uri = "file://host?param1=val1";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());
        std::string out_uri = data_storage_uri.ToUriString();

        StandardUri reparsed = StandardUri::FromUri(out_uri);
        ASSERT_TRUE(reparsed.Valid());
        ASSERT_EQ("host", reparsed.GetHostName());
        ASSERT_EQ("", reparsed.GetPath());
        ASSERT_EQ("val1", reparsed.GetParam("param1"));
    }

    // 多参数含空值和无值，ToUriString拼接后再解析，参数完整性校验
    {
        std::string uri = "file://host/tmp/file?param1=&param2&param3=val3";
        StandardUri data_storage_uri = StandardUri::FromUri(uri);
        ASSERT_TRUE(data_storage_uri.Valid());

        std::string out_uri = data_storage_uri.ToUriString();

        StandardUri reparsed = StandardUri::FromUri(out_uri);
        ASSERT_TRUE(reparsed.Valid());
        ASSERT_EQ("host", reparsed.GetHostName());
        ASSERT_EQ("/tmp/file", reparsed.GetPath());
        ASSERT_EQ("", reparsed.GetParam("param1"));
        ASSERT_EQ("", reparsed.GetParam("param2")); // 无值参数解析为空字符串
        ASSERT_EQ("val3", reparsed.GetParam("param3"));
    }
}

TEST_F(StandardUriTest, TestSerializeWithExtraParamMatchesCanonicalMutation) {
    for (const char *raw_uri : {
             "event_report://host:8080/mem",
             "event_report://host:8080/mem?block=7&phase=add",
             "event_report://user@host:8080/mem?z=last&a=first",
             "file://host/path?empty=&flag",
         }) {
        StandardUri uri = StandardUri::FromUri(raw_uri);
        ASSERT_TRUE(uri.Valid());
        StandardUri expected = uri;
        expected.SetParam("s_version", "0123456789abcdef0123456789abcdef");
        EXPECT_EQ(expected.ToUriString(),
                  uri.ToUriStringWithExtraParam("s_version", "0123456789abcdef0123456789abcdef"));
    }

    StandardUri uri = StandardUri::FromUri("event_report://host:8080/mem?s_version=existing");
    ASSERT_TRUE(uri.Valid());
    EXPECT_TRUE(uri.ToUriStringWithExtraParam("s_version", "replacement").empty());
    EXPECT_TRUE(uri.ToUriStringWithExtraParam("", "value").empty());
    EXPECT_TRUE(StandardUri().ToUriStringWithExtraParam("key", "value").empty());
}

TEST_F(StandardUriTest, TestQueryDelimitersDoNotChangeAuthorityOrPath) {
    const std::string raw_uri = "event_report://cache-host?callback=http://peer/path&owner=user@example.com";
    StandardUri uri(raw_uri);
    ASSERT_TRUE(uri.Valid());
    EXPECT_TRUE(uri.GetUserInfo().empty());
    EXPECT_EQ("cache-host", uri.GetHostName());
    EXPECT_TRUE(uri.GetPath().empty());
    EXPECT_EQ("http://peer/path", uri.GetParam("callback"));
    EXPECT_EQ("user@example.com", uri.GetParam("owner"));
    EXPECT_EQ(raw_uri, uri.ToUriString());
    EXPECT_EQ("event_report://cache-host?callback=http://peer/path&owner=user@example.com&s_version=token",
              uri.ToUriStringWithExtraParam("s_version", "token"));
}

TEST_F(StandardUriTest, TestExtractHostMatchesParsedUri) {
    std::string_view null_host = "keep";
    EXPECT_FALSE(StandardUri::ExtractHostName(static_cast<const char *>(nullptr), null_host));
    EXPECT_EQ(std::make_pair(std::string_view{}, static_cast<int64_t>(0)),
              StandardUri::ExtractHostPortOrEmpty(static_cast<const char *>(nullptr)));
    std::string_view cstr_host;
    ASSERT_TRUE(StandardUri::ExtractHostName("tair://node0:8080/p", cstr_host));
    EXPECT_EQ("node0", cstr_host);
    EXPECT_EQ(std::make_pair(std::string_view("node0"), static_cast<int64_t>(8080)),
              StandardUri::ExtractHostPortOrEmpty("tair://node0:8080/p"));
    struct Case {
        std::string_view uri;
        std::string_view hostname;
        int64_t port; // -1 when host extraction fails.
    };
    const Case cases[] = {
        {"", "", -1},
        {"host?k=7", "", -1},
        {"://h?k=7", "", -1},
        {"file://", "", 0},
        {"file:///?k=7", "", 0},
        {"file://user@:0099/", "", 99},
        {"file://@first@second:0007/path@ignored:bad", "first@second", 7},
        {"file://host?callback=http://user@other:80/path", "host", 0},
        {"file://host/path@ignored:bad?k=7", "host", 0},
        {"file://host:0", "host", 0},
        {"file://host:9223372036854775807", "host", 9223372036854775807},
        {"file://host:9223372036854775808", "", -1},
        {"file://host:", "", -1},
        {"file://host:-0?k=7", "", -1},
        {"file://host:-1", "", -1},
        {"file://host:+1", "", -1},
        {"file://host: 1", "", -1},
        {"file://host:1x/path", "", -1},
        {"file://host:1:2", "", -1},
    };
    for (const Case &test_case : cases) {
        const std::string_view raw = test_case.uri;
        SCOPED_TRACE(std::string(raw));
        StandardUri parsed;
        const bool parse_ok = parsed.Parse(raw);
        const bool valid = test_case.port >= 0;
        EXPECT_EQ(valid || raw == "://h?k=7", parse_ok);
        EXPECT_EQ(valid, parsed.Valid());
        std::string_view hostname;
        ASSERT_EQ(valid, StandardUri::ExtractHostName(raw, hostname));
        const std::pair<std::string_view, int64_t> host_port_pair = StandardUri::ExtractHostPortOrEmpty(raw);
        EXPECT_EQ(parsed.GetHostName(), host_port_pair.first);
        EXPECT_EQ(parsed.GetPort(), host_port_pair.second);
        const std::string host_port =
            host_port_pair.second > 0 ? std::string(host_port_pair.first) + ":" + std::to_string(host_port_pair.second)
                                      : std::string(host_port_pair.first);
        EXPECT_EQ(parsed.GetHostPort(), host_port);
        if (valid) {
            EXPECT_EQ(test_case.hostname, hostname);
            EXPECT_EQ(test_case.port, host_port_pair.second);
            EXPECT_EQ(parsed.GetHostName(), hostname);
            EXPECT_EQ(hostname.data(), host_port_pair.first.data());
            EXPECT_GE(hostname.data(), raw.data());
            EXPECT_LE(hostname.data() + hostname.size(), raw.data() + raw.size());
        }
    }
}

TEST_F(StandardUriTest, TestExtractParamAsMatchesFinalParsedValue) {
    struct Case {
        const char *uri;
        const char *key;
        uint16_t expected;
    };
    const uint16_t initial = 123;
    const Case cases[] = {
        {"h?k=7", "k", initial},
        {"://h?k=7", "k", 7},
        {"p://u:p@h@other:7/p?url=http://peer@host:9/&k=08", "k", 8},
        {"p://h:+1?k=7", "k", initial},
        {"p://h/path&k=7", "k", initial},
        {"p://h?", "k", initial},
        {"p://h?other=7", "k", initial},
        {"p://h?k=1&k=&k=65535&", "k", 65535},
        {"p://h?k=2&k", "k", initial},
        {"p://h?k=2&k=", "k", initial},
        {"p://h?k=2&k=3=4", "k", initial},
        {"p://h?k=2&k=65536", "k", initial},
        {"p://h?k=2&k=7x", "k", initial},
        {"p://h?k=2&k=-1", "k", initial},
        {"p://h?k=2&k=+1", "k", initial},
        {"p://h?k=2&k= 1", "k", initial},
        {"p://h?&=7&", "", 7},
        {"p://h?=7&&ignored=1", "", initial},
    };
    for (const Case &test_case : cases) {
        SCOPED_TRACE(test_case.uri);
        const StandardUri parsed(test_case.uri);
        uint16_t expected = initial;
        parsed.GetParamAs(test_case.key, expected);
        EXPECT_EQ(test_case.expected, expected);
        uint16_t result = initial;
        StandardUri::ExtractParamAs(test_case.uri, test_case.key, result);
        EXPECT_EQ(expected, result);
    }
    const std::string_view signed_uri = "p://h?k=-7";
    const StandardUri parsed(signed_uri);
    int64_t expected = 0;
    parsed.GetParamAs("k", expected);
    int64_t result = 0;
    StandardUri::ExtractParamAs(signed_uri, "k", result);
    EXPECT_EQ(-7, result);
    EXPECT_EQ(expected, result);
}

TEST_F(StandardUriTest, TestExtractValidParamAsMatchesValidParsedValue) {
    struct Case {
        const char *uri;
        const char *key;
        uint64_t expected;
    };
    const uint64_t initial = 999;
    const Case cases[] = {
        {"tair://pool/1/tp0?size=4096", "size", 4096},
        {"tair://user:pass@pool:8080/1?a=1&size=128&size=256", "size", 256},
        {"file:///tmp/block?size=16", "size", 16},
        {"file://?size=32", "size", 32},
        // Empty protocol fails Valid(), so ExtractValidParamAs must leave out unchanged.
        {"://pool/1?size=4096", "size", initial},
        // Missing scheme, bad port, missing key, or invalid numeric value leave out unchanged.
        {"pool/1?size=4096", "size", initial},
        {"tair://pool:-1/1?size=4096", "size", initial},
        {"tair://pool:abc/1?size=4096", "size", initial},
        {"tair://pool:80:90/1?size=4096", "size", initial},
        {"tair://pool/1?other=4096", "size", initial},
        {"tair://pool/1?size=invalid", "size", initial},
        {"tair://pool/1?size=16&size=", "size", initial},
    };
    for (const Case &test_case : cases) {
        SCOPED_TRACE(test_case.uri);
        const StandardUri parsed(test_case.uri);
        uint64_t expected = initial;
        if (parsed.Valid()) {
            parsed.GetParamAs(test_case.key, expected);
        }
        EXPECT_EQ(test_case.expected, expected);

        uint64_t result = initial;
        StandardUri::ExtractValidParamAs(test_case.uri, test_case.key, result);
        EXPECT_EQ(expected, result);
    }
}

TEST_F(StandardUriTest, TestInvalidPort) {
    {
        std::string redis_uri_str = "redis://user:pw@127.0.0.1";
        StandardUri redis_uri = StandardUri::FromUri(redis_uri_str);
        ASSERT_EQ("redis", redis_uri.GetProtocol());
        ASSERT_EQ("user:pw", redis_uri.GetUserInfo());
        ASSERT_EQ("127.0.0.1", redis_uri.GetHostName());
        ASSERT_EQ(0, redis_uri.GetPort()); // default 0
    }
    for (const char *invalid_uri : {
             "redis://user:pw@127.0.0.1:abcd/",
             "redis://user:pw@127.0.0.1:-1/",
             "redis://user:pw@127.0.0.1:-0/",
             "redis://user:pw@127.0.0.1:+6379/",
             "redis://user:pw@127.0.0.1: 6379/",
             "redis://user:pw@127.0.0.1:/",
         }) {
        StandardUri redis_uri = StandardUri::FromUri(invalid_uri);
        ASSERT_FALSE(redis_uri.Valid());

        StandardUri directly_constructed(invalid_uri);
        EXPECT_FALSE(directly_constructed.Valid());
        EXPECT_TRUE(directly_constructed.ToUriString().empty());
        EXPECT_TRUE(directly_constructed.ToUriStringWithExtraParam("key", "value").empty());
    }
}

TEST_F(StandardUriTest, TestToUriStringFormattingEdgeCases) {
    // Full components: protocol, user_info, hostname, large port, path, sorted params.
    StandardUri uri;
    uri.SetProtocol("tairmempool");
    uri.SetUserInfo("user:secret");
    uri.SetHostName("pool-01");
    uri.SetPort(9223372036854775807LL);
    uri.SetPath("/block/42");
    uri.SetParam("z", "last");
    uri.SetParam("a", "first");
    uri.SetParam("empty", "");
    EXPECT_EQ("tairmempool://user:secret@pool-01:9223372036854775807/block/42?a=first&empty=&z=last",
              uri.ToUriString());

    // Port 0 is omitted.
    uri.SetPort(0);
    EXPECT_EQ("tairmempool://user:secret@pool-01/block/42?a=first&empty=&z=last", uri.ToUriString());

    // Minimal valid URI (protocol only, no host/path/params).
    StandardUri minimal("file://");
    ASSERT_TRUE(minimal.Valid());
    EXPECT_EQ("file://", minimal.ToUriString());
}
} // namespace kv_cache_manager
