#include <qlat-utils/show.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

static bool check(const bool ok, const std::string& label)
{
  if (not ok) {
    std::cerr << "FAILED: " << label << std::endl;
    return false;
  }
  return true;
}

static bool is_rejected(const std::string& token, const std::string& label)
{
  try {
    (void)qlat::read_crc32(token);
  } catch (const std::invalid_argument& e) {
    return check(std::string(e.what()).find("read_crc32") != std::string::npos,
                 label + " error names read_crc32");
  } catch (...) {
    std::cerr << "FAILED: " << label << " threw the wrong exception"
              << std::endl;
    return false;
  }
  std::cerr << "FAILED: " << label << " was accepted" << std::endl;
  return false;
}

int main()
{
  using qlat::read_crc32;
  using qlat::show_crc32;
  bool ok = true;
  // Valid qlat writer output (`%08X`) round trips, in both cases, and the
  // surrounding whitespace from a header line or file newline is accepted.
  const uint32_t values[] = {0x0u,        0x1u,        0x0000ABCDu, 0x2144DF1Cu,
                             0x7CA3DD65u, 0x80000000u, 0xFFFFFFFFu};
  for (const uint32_t value : values) {
    const std::string token = show_crc32(value);
    ok = check(token.size() == 8, "writer token width for " + token) and ok;
    ok = check(read_crc32(token) == value, "round trip " + token) and ok;
    ok = check(read_crc32(" " + token + "\n") == value,
               "surrounding whitespace " + token) and
         ok;
    ok = check(read_crc32(token + "\r\n") == value, "CRLF " + token) and ok;
  }
  ok = check(read_crc32("2144DF1C") == 0x2144DF1Cu, "uppercase token") and ok;
  ok = check(read_crc32("d2fe9721") == 0xD2FE9721u, "lowercase token") and ok;
  ok = check(read_crc32("  2144DF1C\n") == 0x2144DF1Cu,
             "trimmed metadata token") and
       ok;
  // Malformed, short, long, and partially consumed tokens are rejected.
  const std::string bad_tokens[] = {"",
                                    "   \n",
                                    "1234567",
                                    "123456789",
                                    "0x2144DF1C",
                                    "ZZZZZZZZ",
                                    "2144DF1G",
                                    "2144DF1",
                                    " 2144DF1C\n trailing",
                                    "2144DF1C x",
                                    "2144 DF1C",
                                    "-2144DF1",
                                    "+2144DF1C",
                                    "2144DF1Cxyz",
                                    "12345678 90",
                                    "2144DF1C\n12345678"};
  for (const std::string& token : bad_tokens) {
    ok = is_rejected(token, "token '" + token + "'") and ok;
  }
  if (not ok) {
    return 1;
  }
  std::cout << "read_crc32 C++ contract checks passed" << std::endl;
  return 0;
}
