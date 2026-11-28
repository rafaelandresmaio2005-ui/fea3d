// FEA3D test bench firmware (pedido 32): ESP32 + HX711 load cell, optional quadrature
// linear encoder for the displacement, calibrated readings sent over USB serial.
//
// Wiring (ESP32 DevKit, no strapping pins used):
//   HX711 DOUT -> GPIO16, HX711 SCK -> GPIO17, HX711 VCC -> 3V3, GND -> GND
//   (RATE pin of the HX711 board to VCC for 80 samples/s, to GND for 10 samples/s)
//   Encoder A -> GPIO32, Encoder B -> GPIO33 (internal pull-ups; 3.3 V signals only)
//
// Serial protocol, 115200 baud, one line per message, fields separated by commas:
//   from the bench:
//     D,<ms>,<raw>,<force N>,<displacement mm>   a sample (while streaming)
//     I,FEA3D-bench,<version>,<N per count>,<offset counts>,<mm per encoder count>
//     OK,<command>   /   ERR,<message>
//   to the bench:
//     S          start streaming          P          pause streaming
//     T          tare (zero force)        Z          zero the displacement
//     C <grams>  calibrate with a known mass hanging on the cell (after T)
//     E <mm>     millimetres per encoder count (e.g. 0.005 for a 5 µm scale)
//     I          info                     ?          help
// The calibration (N per count, offset, mm per count) is kept in flash (NVS).

#include <Arduino.h>
#include <Preferences.h>

#ifndef FEA3D_BENCH_VERSION
#define FEA3D_BENCH_VERSION "dev"
#endif

static const int PIN_DOUT = 16;
static const int PIN_SCK = 17;
static const int PIN_ENC_A = 32;
static const int PIN_ENC_B = 33;
static const float GRAVITY = 9.80665f;  // m/s², standard

Preferences store;
float newtonsPerCount = 1.0f;  // calibration slope
long offsetCounts = 0;         // tare
float mmPerCount = 0.0f;       // 0: no encoder
bool streaming = false;
String line;

volatile long encoderCount = 0;
volatile uint8_t encoderState = 0;

// ----- HX711 (bit-banged, channel A gain 128) -----

bool hx711Ready() { return digitalRead(PIN_DOUT) == LOW; }

long hx711Read() {
  while (!hx711Ready()) {
    delayMicroseconds(50);
  }
  unsigned long value = 0;
  noInterrupts();  // the clock must not stretch past 60 µs or the chip powers down
  for (int i = 0; i < 24; i++) {
    digitalWrite(PIN_SCK, HIGH);
    delayMicroseconds(1);
    value = (value << 1) | digitalRead(PIN_DOUT);
    digitalWrite(PIN_SCK, LOW);
    delayMicroseconds(1);
  }
  digitalWrite(PIN_SCK, HIGH);  // 25th pulse: channel A, gain 128 for the next reading
  delayMicroseconds(1);
  digitalWrite(PIN_SCK, LOW);
  interrupts();
  if (value & 0x800000UL) {  // sign-extend the 24-bit two's complement value
    value |= 0xFF000000UL;
  }
  return static_cast<long>(value);
}

long hx711Average(int samples) {
  long long sum = 0;
  for (int i = 0; i < samples; i++) {
    sum += hx711Read();
  }
  return static_cast<long>(sum / samples);
}

// ----- quadrature encoder -----

void IRAM_ATTR onEncoder() {
  // Gray-code state machine: +1 or -1 per valid transition, 0 for a bounce.
  static const int8_t step[16] = {0, -1, 1, 0, 1, 0, 0, -1, -1, 0, 0, 1, 0, 1, -1, 0};
  uint8_t now = (digitalRead(PIN_ENC_A) << 1) | digitalRead(PIN_ENC_B);
  encoderState = ((encoderState << 2) | now) & 0x0F;
  encoderCount += step[encoderState];
}

// ----- settings -----

void loadSettings() {
  store.begin("fea3d", true);
  newtonsPerCount = store.getFloat("npc", 1.0f);
  offsetCounts = store.getLong("offset", 0);
  mmPerCount = store.getFloat("mmpc", 0.0f);
  store.end();
}

void saveSettings() {
  store.begin("fea3d", false);
  store.putFloat("npc", newtonsPerCount);
  store.putLong("offset", offsetCounts);
  store.putFloat("mmpc", mmPerCount);
  store.end();
}

void info() {
  Serial.printf("I,FEA3D-bench,%s,%.9g,%ld,%.9g\n", FEA3D_BENCH_VERSION, newtonsPerCount,
                offsetCounts, mmPerCount);
}

void help() {
  Serial.println("# S start, P pause, T tare, Z zero displacement, C <g> calibrate,");
  Serial.println("# E <mm> mm per encoder count, I info");
}

// ----- commands -----

void command(String text) {
  text.trim();
  if (text.length() == 0) return;
  char c = toupper(text.charAt(0));
  String argument = text.substring(1);
  argument.trim();
  switch (c) {
    case 'S':
      streaming = true;
      Serial.println("OK,S");
      break;
    case 'P':
      streaming = false;
      Serial.println("OK,P");
      break;
    case 'T':
      offsetCounts = hx711Average(40);
      saveSettings();
      Serial.printf("OK,T,%ld\n", offsetCounts);
      break;
    case 'Z':
      noInterrupts();
      encoderCount = 0;
      interrupts();
      Serial.println("OK,Z");
      break;
    case 'C': {
      float grams = argument.toFloat();
      long counts = hx711Average(40) - offsetCounts;
      if (grams <= 0 || counts == 0) {
        Serial.println("ERR,calibrate with C <grams> after T, with the mass on the cell");
        break;
      }
      newtonsPerCount = grams / 1000.0f * GRAVITY / static_cast<float>(counts);
      saveSettings();
      Serial.printf("OK,C,%.9g\n", newtonsPerCount);
      break;
    }
    case 'E': {
      float mm = argument.toFloat();
      if (mm <= 0) {
        Serial.println("ERR,E <mm per count> must be positive");
        break;
      }
      mmPerCount = mm;
      saveSettings();
      Serial.printf("OK,E,%.9g\n", mmPerCount);
      break;
    }
    case 'I':
      info();
      break;
    case '?':
      help();
      break;
    default:
      Serial.printf("ERR,unknown command %c\n", c);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_SCK, OUTPUT);
  digitalWrite(PIN_SCK, LOW);
  pinMode(PIN_DOUT, INPUT);
  pinMode(PIN_ENC_A, INPUT_PULLUP);
  pinMode(PIN_ENC_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_A), onEncoder, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_B), onEncoder, CHANGE);
  loadSettings();
  delay(200);
  info();
}

void loop() {
  while (Serial.available()) {
    char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      command(line);
      line = "";
    } else if (line.length() < 64) {
      line += c;
    }
  }
  if (streaming && hx711Ready()) {
    long raw = hx711Read();
    float force = (raw - offsetCounts) * newtonsPerCount;
    noInterrupts();
    long counts = encoderCount;
    interrupts();
    float displacement = counts * mmPerCount;
    Serial.printf("D,%lu,%ld,%.5f,%.5f\n", millis(), raw, force, displacement);
  }
}
