#include <Servo.h>

Servo myServo;
String inputString = "";
int targetAngle = 90;  // 初期角度

// サーボ仕様
const int minPulse = 900;   // パルス幅最小値
const int maxPulse = 2100;  // パルス幅最大値
const int maxAngle = 200;   // 限界角度

void setup() {
  Serial.begin(115200);
  myServo.attach(9, minPulse, maxPulse); // パルス幅指定でattach
  myServo.writeMicroseconds(angleToPulse(targetAngle));
}

void loop() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n') {
      targetAngle = inputString.toInt();

      // 入力角度を0°～200°に制限
      targetAngle = constrain(targetAngle, 0, maxAngle);

      // パルス幅に変換してサーボに送信
      myServo.writeMicroseconds(angleToPulse(targetAngle));

      inputString = ""; // バッファクリア
    } else {
      inputString += c;
    }
  }
}

// 角度(0°～200°) → パルス幅(900μs～2100μs)への変換
int angleToPulse(int angle) {
  return map(angle, 0, maxAngle, minPulse, maxPulse);
}
