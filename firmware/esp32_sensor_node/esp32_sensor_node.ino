/*
 * RAKSHAK-HUMS Edge Sensor Node Firmware
 * Hardware: ESP32 + MPU6050 (3-Axis Accelerometer) + MAX6675 (K-Type Thermocouple)
 * Sampling Rate: 200 Hz (5ms loop interval)
 */

#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include "max6675.h"

Adafruit_MPU6050 mpu;

// MAX6675 SPI Pin Definitions
const int THERMO_DO  = 19;
const int THERMO_CS  = 5;
const int THERMO_CLK = 18;
MAX6675 thermocouple(THERMO_CLK, THERMO_CS, THERMO_DO);

// Onboard Status LED
const int STATUS_LED = 2;

unsigned long lastTempReadMs = 0;
float latestTempC = 28.0;

void setup() {
  Serial.begin(115200);
  pinMode(STATUS_LED, OUTPUT);

  if (!mpu.begin()) {
    Serial.println("ERROR:MPU6050_NOT_FOUND");
    while (1) {
      digitalWrite(STATUS_LED, !digitalRead(STATUS_LED));
      delay(150);
    }
  }

  // Configure +/- 8G dynamic range and 94Hz hardware anti-aliasing filter
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setFilterBandwidth(MPU6050_BAND_94_HZ);
  digitalWrite(STATUS_LED, HIGH);
  delay(500);
}

void loop() {
  sensors_event_t accel, gyro, temp;
  mpu.getEvent(&accel, &gyro, &temp);

  // MAX6675 requires >=220ms conversion window
  if (millis() - lastTempReadMs >= 250) {
    float reading = thermocouple.readCelsius();
    if (!isnan(reading) && reading > -40.0 && reading < 800.0) {
      latestTempC = reading;
    }
    lastTempReadMs = millis();
  }

  // Stream CSV frame: ax,ay,az,temp_c
  Serial.print(accel.acceleration.x, 4);
  Serial.print(",");
  Serial.print(accel.acceleration.y, 4);
  Serial.print(",");
  Serial.print(accel.acceleration.z, 4);
  Serial.print(",");
  Serial.println(latestTempC, 2);

  delay(5); // ~200 Hz sampling cadence
}
