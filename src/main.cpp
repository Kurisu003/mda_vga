#include <Arduino.h>
#include "soc/rtc_cntl_reg.h"
#include "soc/rtc_wdt.h"
#include "soc/timer_group_struct.h"
#include "soc/timer_group_reg.h"

volatile uint32_t *const GPIO_SET = (volatile uint32_t *)0x3FF44008;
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
    TIMERG1.wdt_wprotect = 0;                   \
    TIMERG1.wdt_wprotect = TIMG_WDT_WKEY_VALUE; \
    TIMERG1.wdt_feed = 1;                       \
    TIMERG1.wdt_wprotect = 0;                   \
  } while (0)

#define CYCLES_PER_LINE 13021
#define CYCLES_HSYNC 120
#define CYCLES_ACTIVE 10500

// ── Coordinate system ─────────────────────────────────────────────────────────
// X: 0–639  (logical pixels across the active line)
// Y: 0–349  (scanlines)
// Aspect correction: a logical pixel is not square.
// Active width in cycles = 10500, height = 350 lines.
// To make circles look round, X radii are scaled by (CYCLES_ACTIVE / 640)
// and compared against Y radii scaled by (CYCLES_ACTIVE / 350) implicitly
// via the aspect ratio factor below.
//
// aspect = (CYCLES_ACTIVE / 640) / (CYCLES_ACTIVE / 350)
//        = 350 / 640  ≈ 0.547
// So 1 unit of Y spans ~1.83 units of X visually.
// We correct by scaling dx by aspect when doing circle math.

#define SCREEN_W 640
#define SCREEN_H 350
// Aspect numerator/denominator kept as integers to avoid floats in IRAM
#define ASPECT_NUM 350 // Y pixels
#define ASPECT_DEN 640 // X pixels

// ── Segment table ─────────────────────────────────────────────────────────────
// Each scanline can have up to MAX_TOGGLES video pin transitions.
// Shapes are additive: call draw* multiple times before renderFrame().
#define MAX_TOGGLES 16

struct DRAM_ATTR LineSegs
{
  uint32_t toggle[MAX_TOGGLES];
  int count;
};

static LineSegs DRAM_ATTR segs[SCREEN_H];

static uint32_t DRAM_ATTR vsync_bit;
static uint32_t DRAM_ATTR video_bit;
static uint32_t DRAM_ATTR hsync_bit;

// ── Internal helpers ──────────────────────────────────────────────────────────

// Convert logical X (0–639) to cycle offset from line start
static inline uint32_t xToCycles(int x)
{
  if (x < 0)
    x = 0;
  if (x >= SCREEN_W)
    x = SCREEN_W - 1;
  return CYCLES_HSYNC + (uint32_t)((long)x * CYCLES_ACTIVE / SCREEN_W);
}

// Insert a pair of toggle points (on, off) into a scanline, kept sorted
static void addSpan(int y, int xLeft, int xRight)
{
  if (y < 0 || y >= SCREEN_H)
    return;
  if (xLeft > xRight)
    return;
  if (xLeft >= SCREEN_W)
    return;
  if (xRight < 0)
    return;

  LineSegs &s = segs[y];
  if (s.count + 2 > MAX_TOGGLES)
    return; // full

  uint32_t cL = xToCycles(max(xLeft, 0));
  uint32_t cR = xToCycles(min(xRight, SCREEN_W - 1));

  // Insert sorted (simple insertion — MAX_TOGGLES is tiny)
  // We insert cL then cR then bubble them into place
  auto insert = [&](uint32_t v)
  {
    int i = s.count++;
    s.toggle[i] = v;
    while (i > 0 && s.toggle[i - 1] > s.toggle[i])
    {
      uint32_t tmp = s.toggle[i - 1];
      s.toggle[i - 1] = s.toggle[i];
      s.toggle[i] = tmp;
      i--;
    }
  };
  insert(cL);
  insert(cR);
}

// ── Public API ────────────────────────────────────────────────────────────────

// Call once before any draw* calls to wipe the segment table
void clearFrame()
{
  for (int y = 0; y < SCREEN_H; y++)
    segs[y].count = 0;
}

// Draw a hollow circle.
// cx, cy : centre in logical pixels (0–639, 0–349)
// radius : radius in logical Y-pixel units (so it looks round on screen)
// thickness : stroke width in Y-pixel units
void drawCircle(int cx, int cy, int radius, int thickness = 3)
{
  int rOuter = radius + thickness;
  int rInner = radius - thickness;

  for (int y = 0; y < SCREEN_H; y++)
  {
    int dy = y - cy;

    // Apply aspect correction to dy so the circle looks round.
    // We scale dy into X-pixel space: dyX = dy * ASPECT_DEN / ASPECT_NUM
    // Then compare against rOuter/rInner in X-pixel units.
    // Integer version: dyScaled = dy * 640 / 350
    long dyX = (long)dy * ASPECT_DEN / ASPECT_NUM;

    long discOuter = (long)rOuter * rOuter - dyX * dyX;
    if (discOuter < 0)
      continue;

    int xOL = cx - (int)sqrtf((float)discOuter);
    int xOR = cx + (int)sqrtf((float)discOuter);

    long discInner = (long)rInner * rInner - dyX * dyX;

    if (discInner <= 0)
    {
      // Top/bottom cap: solid band
      addSpan(y, xOL, xOR);
    }
    else
    {
      int xIL = cx - (int)sqrtf((float)discInner);
      int xIR = cx + (int)sqrtf((float)discInner);
      // Left stroke
      addSpan(y, xOL, xIL);
      // Right stroke
      addSpan(y, xIR, xOR);
    }
  }
}

// Draw a filled rectangle.
// x, y : top-left corner in logical pixels
// w, h : width and height in logical pixels
void drawRect(int x, int y, int w, int h)
{
  for (int row = y; row < y + h; row++)
  {
    addSpan(row, x, x + w - 1);
  }
}

// Draw a hollow rectangle (outline only).
// x, y : top-left corner
// w, h : width and height
// thickness : border width in scanlines/pixels
void drawRectOutline(int x, int y, int w, int h, int thickness = 2)
{
  // Top and bottom bars
  for (int t = 0; t < thickness; t++)
  {
    addSpan(y + t, x, x + w - 1);
    addSpan(y + h - 1 - t, x, x + w - 1);
  }
  // Left and right bars (excluding corners already drawn)
  for (int row = y + thickness; row < y + h - thickness; row++)
  {
    addSpan(row, x, x + thickness - 1);
    addSpan(row, x + w - thickness, x + w - 1);
  }
}

// ── Video task ────────────────────────────────────────────────────────────────
void IRAM_ATTR videoTask(void *)
{
  DISABLE_TASK_INTERRUPTS();

  while (true)
  {

    for (int y = 0; y < SCREEN_H; y++)
    {
      uint32_t t = ccount();
      const LineSegs &s = segs[y];

      *GPIO_CLEAR = video_bit;
      *GPIO_SET = vsync_bit;
      *GPIO_CLEAR = hsync_bit;
      while ((ccount() - t) < CYCLES_HSYNC)
        ;
      *GPIO_SET = hsync_bit;

      // Walk toggles: even index = turn ON, odd index = turn OFF
      bool on = false;
      for (int i = 0; i < s.count; i++)
      {
        while ((ccount() - t) < s.toggle[i])
          ;
        if (!on)
          *GPIO_SET = video_bit;
        else
          *GPIO_CLEAR = video_bit;
        on = !on;
      }
      *GPIO_CLEAR = video_bit;

      while ((ccount() - t) < CYCLES_PER_LINE)
        ;
    }

    for (int y = 350; y < 353; y++)
    {
      uint32_t t = ccount();
      *GPIO_CLEAR = video_bit;
      *GPIO_CLEAR = vsync_bit;
      *GPIO_CLEAR = hsync_bit;
      while ((ccount() - t) < CYCLES_HSYNC)
        ;
      *GPIO_SET = hsync_bit;
      while ((ccount() - t) < CYCLES_PER_LINE)
        ;
      FEED_WDT();
    }

    for (int y = 353; y < 370; y++)
    {
      uint32_t t = ccount();
      *GPIO_CLEAR = video_bit;
      *GPIO_SET = vsync_bit;
      *GPIO_CLEAR = hsync_bit;
      while ((ccount() - t) < CYCLES_HSYNC)
        ;
      *GPIO_SET = hsync_bit;
      while ((ccount() - t) < CYCLES_PER_LINE)
        ;
    }
  }
}

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup()
{
  Serial.begin(115200);

  vsync_bit = (1UL << PIN_VSYNC);
  video_bit = (1UL << PIN_VIDEO);
  hsync_bit = (1UL << PIN_HSYNC);

  WRITE_PERI_REG(RTC_CNTL_WDTWPROTECT_REG, RTC_CNTL_WDT_WKEY_VALUE);
  WRITE_PERI_REG(RTC_CNTL_WDTCONFIG0_REG, 0);
  WRITE_PERI_REG(RTC_CNTL_WDTWPROTECT_REG, 0);
  disableCore0WDT();

  pinMode(PIN_VIDEO, OUTPUT);
  pinMode(PIN_HSYNC, OUTPUT);
  pinMode(PIN_VSYNC, OUTPUT);

  *GPIO_SET = (1UL << PIN_HSYNC);
  *GPIO_SET = (1UL << PIN_VSYNC);
  *GPIO_CLEAR = (1UL << PIN_VIDEO);

  // ── Draw your scene here ───────────────────────────────────────────────────
  clearFrame();

  drawCircle(320, 175, 80);              // centred circle, radius 80
  drawRectOutline(100, 50, 200, 150, 3); // hollow rect, top-left (100,50), 200×150
  drawRect(400, 220, 80, 60);            // filled rect, top-left (400,220), 80×60

  // ──────────────────────────────────────────────────────────────────────────

  xTaskCreatePinnedToCore(videoTask, "video", 4096, NULL, 24, NULL, 1);
}

void loop()
{
  vTaskDelay(portMAX_DELAY);
}