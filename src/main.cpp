#include <Arduino.h>
#include <SPIFFS.h>
#include "soc/rtc_cntl_reg.h"
#include "soc/rtc_wdt.h"
#include "soc/timer_group_struct.h"
#include "soc/timer_group_reg.h"

volatile uint32_t *const GPIO_SET   = (volatile uint32_t *)0x3FF44008;
volatile uint32_t *const GPIO_CLEAR = (volatile uint32_t *)0x3FF4400C;

#define PIN_HSYNC 23
#define PIN_VSYNC 15
#define PIN_VIDEO 21

static inline uint32_t IRAM_ATTR ccount()
{
  uint32_t r;
  __asm__ __volatile__("rsr %0, ccount" : "=r"(r));
  return r;
}

#define DISABLE_TASK_INTERRUPTS() __asm__ __volatile__("rsil a2, 5\n" : : : "a2")

#define FEED_WDT()                              \
  do                                            \
  {                                             \
    TIMERG0.wdt_wprotect = TIMG_WDT_WKEY_VALUE; \
    TIMERG0.wdt_feed = 1;                       \
    TIMERG0.wdt_wprotect = 0;                   \
    TIMERG1.wdt_wprotect = TIMG_WDT_WKEY_VALUE; \
    TIMERG1.wdt_feed = 1;                       \
    TIMERG1.wdt_wprotect = 0;                   \
  } while (0)

#define CYCLES_PER_LINE 13021
#define CYCLES_HSYNC    120
#define CYCLES_ACTIVE   10500

// Logical resolution sent over serial.  Each logical pixel is displayed as a
// 2×2 block on the physical 640×350 VGA output — half the data, ~4× the fps.
#define SCREEN_W      320
#define SCREEN_H      175
#define BYTES_PER_ROW (SCREEN_W / 8)           // 40
#define FRAME_BYTES   (BYTES_PER_ROW * SCREEN_H)  // 7000

// Double framebuffer: receiveTask writes the idle buffer, then swaps display_idx.
// videoTask snapshots display_idx once per frame so it never reads a half-written frame.
static uint8_t DRAM_ATTR framebuf[2][SCREEN_H][BYTES_PER_ROW];
static volatile int DRAM_ATTR display_idx = 0;

static uint32_t DRAM_ATTR vsync_bit;
static uint32_t DRAM_ATTR video_bit;
static uint32_t DRAM_ATTR hsync_bit;

// ── File-command protocol ─────────────────────────────────────────────────────
// PC→MCU: [0xAB 0xCD 0xEF 0x02] + cmd(1) + arg_len(2 BE) + arg_bytes
// MCU→PC: [0xAB 0xCD 0xEF 0x03] + status(1) + data_len(2 BE) + data_bytes
#define CMD_BUF_SIZE  8192
#define MC_CMD_LIST   0x01
#define MC_CMD_READ   0x02
#define MC_CMD_WRITE  0x03
#define MC_CMD_DEL    0x04

static uint8_t s_cmdBuf[CMD_BUF_SIZE + 1];
static uint8_t s_rspBuf[CMD_BUF_SIZE];

static const uint8_t RSP_SYNC[4] = {0xAB, 0xCD, 0xEF, 0x03};

static void sendResponse(uint8_t status, const uint8_t *data, uint16_t dataLen)
{
  Serial.write(RSP_SYNC, 4);
  Serial.write(status);
  Serial.write((uint8_t)(dataLen >> 8));
  Serial.write((uint8_t)(dataLen & 0xFF));
  if (data && dataLen > 0)
    Serial.write(data, dataLen);
  Serial.flush();
}

static void cmdListDir(uint16_t /*pathLen*/)
{
  // SPIFFS root may not pass isDirectory() — don't check it, just open and iterate.
  File root = SPIFFS.open("/");
  if (!root) { sendResponse(0x01, nullptr, 0); return; }
  uint16_t pos = 0;
  File entry = root.openNextFile();
  while (entry && pos < (uint16_t)(sizeof(s_rspBuf) - 64))
  {
    String name = String(entry.name());
    if (name.startsWith("/")) name = name.substring(1);
    // SPIFFS is flat; entries are files only
    uint32_t sz   = (uint32_t)entry.size();
    uint8_t  nlen = (uint8_t)min((int)name.length(), 255);
    s_rspBuf[pos++] = 0;   // kind = file
    s_rspBuf[pos++] = nlen;
    memcpy(s_rspBuf + pos, name.c_str(), nlen);
    pos += nlen;
    s_rspBuf[pos++] = (uint8_t)(sz >> 24);
    s_rspBuf[pos++] = (uint8_t)(sz >> 16);
    s_rspBuf[pos++] = (uint8_t)(sz >> 8);
    s_rspBuf[pos++] = (uint8_t)(sz & 0xFF);
    entry.close();
    entry = root.openNextFile();
  }
  root.close();
  sendResponse(0x00, s_rspBuf, pos);
}

static void cmdReadFile(uint16_t pathLen)
{
  String path = String((char *)s_cmdBuf);
  if (!path.startsWith("/")) path = "/" + path;
  File f = SPIFFS.open(path, FILE_READ);
  if (!f || f.isDirectory()) { if (f) f.close(); sendResponse(0x01, nullptr, 0); return; }
  size_t got = f.read(s_rspBuf, min((size_t)f.size(), (size_t)sizeof(s_rspBuf)));
  f.close();
  sendResponse(0x00, s_rspBuf, (uint16_t)got);
}

static void cmdWriteFile(uint16_t argLen)
{
  if (argLen < 2) { sendResponse(0x01, nullptr, 0); return; }
  uint16_t plen = ((uint16_t)s_cmdBuf[0] << 8) | s_cmdBuf[1];
  if (plen + 2 > argLen) { sendResponse(0x01, nullptr, 0); return; }
  char pathStr[256] = {};
  memcpy(pathStr, s_cmdBuf + 2, min(plen, (uint16_t)255));
  String path = String(pathStr);
  if (!path.startsWith("/")) path = "/" + path;
  uint8_t *fileData = s_cmdBuf + 2 + plen;
  uint16_t fileLen  = argLen - 2 - plen;
  File f = SPIFFS.open(path, FILE_WRITE);
  if (!f) { sendResponse(0x01, nullptr, 0); return; }
  f.write(fileData, fileLen);
  f.close();
  sendResponse(0x00, nullptr, 0);
}

static void cmdDeleteFile(uint16_t /*pathLen*/)
{
  String path = String((char *)s_cmdBuf);
  if (!path.startsWith("/")) path = "/" + path;
  sendResponse(SPIFFS.remove(path) ? 0x00 : 0x01, nullptr, 0);
}

static void handleCommand()
{
  uint8_t cmd = 0;
  { int c; while ((c = Serial.read()) < 0) vTaskDelay(1); cmd = (uint8_t)c; }

  uint8_t lenBuf[2];
  if (Serial.readBytes((char *)lenBuf, 2) != 2) { sendResponse(0xFF, nullptr, 0); return; }
  uint16_t argLen = ((uint16_t)lenBuf[0] << 8) | lenBuf[1];
  if (argLen > CMD_BUF_SIZE) argLen = CMD_BUF_SIZE;
  Serial.readBytes((char *)s_cmdBuf, argLen);
  s_cmdBuf[argLen] = 0;

  switch (cmd)
  {
    case MC_CMD_LIST:  cmdListDir(argLen);  break;
    case MC_CMD_READ:  cmdReadFile(argLen); break;
    case MC_CMD_WRITE: cmdWriteFile(argLen); break;
    case MC_CMD_DEL:   cmdDeleteFile(argLen); break;
    default:           sendResponse(0xFF, nullptr, 0); break;
  }
}

// ── Receive task (Core 0) ─────────────────────────────────────────────────────
// Serial.begin() is called here so the UART ISR is allocated to Core 0.
// videoTask on Core 1 permanently masks Core 1 interrupts via rsil — calling
// Serial.begin() from setup() (Core 1) would block the ISR forever.
//
// Protocol: 4-byte sync [0xAB 0xCD 0xEF 0x01] + FRAME_BYTES raw 1-bit pixels.
void receiveTask(void *)
{
  Serial.setRxBufferSize(8192);
  Serial.begin(921600);
  Serial.setTimeout(2000);

  static const uint8_t SYNC_PREFIX[3] = {0xAB, 0xCD, 0xEF};

  while (true)
  {
    // Match 3-byte sync prefix
    int matched = 0;
    while (matched < 3)
    {
      int c = Serial.read();
      if (c < 0) { vTaskDelay(1); continue; }
      if ((uint8_t)c == SYNC_PREFIX[matched])
        matched++;
      else
        matched = ((uint8_t)c == SYNC_PREFIX[0]) ? 1 : 0;
    }

    // Read packet type byte
    uint8_t pkt_type = 0;
    { int c; while ((c = Serial.read()) < 0) vTaskDelay(1); pkt_type = (uint8_t)c; }

    if (pkt_type == 0x01)
    {
      // Frame packet — write into the idle buffer and flip
      int write_buf = 1 - display_idx;
      uint8_t *dst  = (uint8_t *)framebuf[write_buf];
      size_t got = 0;
      while (got < FRAME_BYTES)
      {
        size_t n = Serial.readBytes(dst + got, FRAME_BYTES - got);
        if (n == 0) break;
        got += n;
      }
      if (got == FRAME_BYTES)
        display_idx = write_buf;
    }
    else if (pkt_type == 0x02)
    {
      // Command packet — process and send response
      handleCommand();
    }
    // Unknown type: ignore and re-sync
  }
}

// ── Video task (Core 1) ───────────────────────────────────────────────────────
void IRAM_ATTR videoTask(void *)
{
  DISABLE_TASK_INTERRUPTS();

  const uint32_t px_step = CYCLES_ACTIVE / SCREEN_W;

  while (true)
  {
    // Snapshot once so every line in this frame reads the same buffer
    int buf = display_idx;

    // ── Active lines (SCREEN_H logical rows × 2 VGA scan lines each = 350) ──
    for (int y = 0; y < SCREEN_H; y++)
    {
      const uint8_t *row = framebuf[buf][y];

      for (int rep = 0; rep < 2; rep++)
      {
        uint32_t t = ccount();

        *GPIO_CLEAR = video_bit;
        *GPIO_SET   = vsync_bit;
        *GPIO_CLEAR = hsync_bit;
        while ((ccount() - t) < CYCLES_HSYNC) {}
        *GPIO_SET = hsync_bit;

        // px_step = CYCLES_ACTIVE / SCREEN_W = 10500/320 = 32 cycles per logical
        // pixel, which is exactly 2 physical pixels wide at the original rate.
        uint32_t px_offset = CYCLES_HSYNC;
        for (int b = 0; b < BYTES_PER_ROW; b++)
        {
          uint8_t byte = row[b];
          uint8_t mask = 0x80;
          for (int i = 0; i < 8; i++)
          {
            while ((ccount() - t) < px_offset) {}
            if (byte & mask) *GPIO_SET   = video_bit;
            else             *GPIO_CLEAR = video_bit;
            mask >>= 1;
            px_offset += px_step;
          }
        }
        *GPIO_CLEAR = video_bit;

        while ((ccount() - t) < CYCLES_PER_LINE) {}
      }
    }

    // ── VSync pulse (3 lines) ─────────────────────────────────────────────
    for (int y = 350; y < 353; y++)
    {
      uint32_t t = ccount();
      *GPIO_CLEAR = video_bit;
      *GPIO_CLEAR = vsync_bit;
      *GPIO_CLEAR = hsync_bit;
      while ((ccount() - t) < CYCLES_HSYNC) {}
      *GPIO_SET = hsync_bit;
      while ((ccount() - t) < CYCLES_PER_LINE) {}
      FEED_WDT();
    }

    // ── Back porch (17 lines) ─────────────────────────────────────────────
    for (int y = 353; y < 370; y++)
    {
      uint32_t t = ccount();
      *GPIO_CLEAR = video_bit;
      *GPIO_SET   = vsync_bit;
      *GPIO_CLEAR = hsync_bit;
      while ((ccount() - t) < CYCLES_HSYNC) {}
      *GPIO_SET = hsync_bit;
      while ((ccount() - t) < CYCLES_PER_LINE) {}
    }
  }
}

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup()
{
  vsync_bit = (1UL << PIN_VSYNC);
  video_bit = (1UL << PIN_VIDEO);
  hsync_bit = (1UL << PIN_HSYNC);

  WRITE_PERI_REG(RTC_CNTL_WDTWPROTECT_REG, RTC_CNTL_WDT_WKEY_VALUE);
  WRITE_PERI_REG(RTC_CNTL_WDTCONFIG0_REG, 0);
  WRITE_PERI_REG(RTC_CNTL_WDTWPROTECT_REG, 0);
  disableCore0WDT();

  // Mount SPIFFS here (before tasks start) so the 4 KB task stacks are not
  // blown by the filesystem initialisation code.
  SPIFFS.begin(true);   // true = format on first boot if partition is empty

  memset(framebuf, 0, sizeof(framebuf));

  pinMode(PIN_VIDEO, OUTPUT);
  pinMode(PIN_HSYNC, OUTPUT);
  pinMode(PIN_VSYNC, OUTPUT);

  *GPIO_SET   = (1UL << PIN_HSYNC);
  *GPIO_SET   = (1UL << PIN_VSYNC);
  *GPIO_CLEAR = (1UL << PIN_VIDEO);

  xTaskCreatePinnedToCore(receiveTask, "recv",  8192, NULL,  5, NULL, 0);
  xTaskCreatePinnedToCore(videoTask,   "video", 4096, NULL, 24, NULL, 1);
}

void loop()
{
  vTaskDelay(portMAX_DELAY);
}
