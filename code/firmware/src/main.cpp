#include <Arduino.h>
#include <AccelStepper.h>
#include "../lib/types.h" // 假设这个文件定义了 vector3, points, matrix4
#include <Servo.h>
#include <math.h>

Servo myServo;

const float B_E_val[4][4] = {
    {1, 0, 0, 0},
    {0, 1, 0, 0},
    {0, 0, 1, 0},
    {0, 0, 0, 1}
};

const int X1_STEP = 54, X1_DIR = 55;
const int Y1_STEP = 60, Y1_DIR = 61;
const int X2_STEP = 46, X2_DIR = 48;
const int Y2_STEP = 26, Y2_DIR = 28;

const int X1_EN = 38;//X 下
const int Y1_EN = 56;//Y
const int X2_EN = 62;//Z 上
const int Y2_EN = 24;//E0

const int X1_LIMIT = 3;  
const int Y1_LIMIT = 2;   
const int X2_LIMIT = 14; 
const int Y2_LIMIT = 15;  

AccelStepper stepperX1(AccelStepper::DRIVER,X1_STEP,X1_DIR);
AccelStepper stepperY1(AccelStepper::DRIVER,Y1_STEP,Y1_DIR);
AccelStepper stepperX2(AccelStepper::DRIVER,X2_STEP,X2_DIR);
AccelStepper stepperY2(AccelStepper::DRIVER,Y2_STEP,Y2_DIR);

const float steps_per_mm = 1600.0f; 
const int backoff_mm = 20; // <-- 已在 homeAllAxes 中使用
const long backoff_steps = (long)(backoff_mm * steps_per_mm);

points IK(vector3 P, vector3 n);
matrix4 calculateT_CD(float x1, float y1, float x2, float y2);

float P1_x = 0, P1_y = 0, P2_x = 0, P2_y = 0;

const float LIMIT_MIN = -20.0f;
const float LIMIT_MAX = 20.0f;

bool velocity_mode = false;           // 是否处于 LQR 速度控制模式
unsigned long last_vel_cmd_time = 0;  // 上次收到速度指令的时间
const unsigned long VEL_TIMEOUT = 500;

String serialBuffer = "";

volatile bool stopRequested = false;

void handleCommand(String cmd);
void moveAxis(const String& axis, float pos_mm);
void push(float distance_mm);
void homeAllAxes();
void stopAllMotors();
void gotoPosition(const String& axis, float target_mm); 
void handleGotoCommand(String cmd);
void checkSerialForStop(); 
void handleVelCommand(String cmd);    // [新增] 处理速度指令
void checkVelocityTimeout();
bool is_position_mode_running = false; // 用于追踪位置模式是否结束
void checkEmergencyStopInHoming();

const float DEFAULT_MAX_SPEED_MM_S = 1.0f;
void setup() {
  Serial.begin(115200); // 建议 LQR 控制时波特率提高到 115200 或更高

  pinMode(X1_EN,OUTPUT); digitalWrite(X1_EN,HIGH);
  pinMode(Y1_EN,OUTPUT); digitalWrite(Y1_EN,HIGH);
  pinMode(X2_EN,OUTPUT); digitalWrite(X2_EN,HIGH);
  pinMode(Y2_EN,OUTPUT); digitalWrite(Y2_EN,HIGH);

  pinMode(X1_LIMIT,INPUT_PULLUP);
  pinMode(Y1_LIMIT,INPUT_PULLUP);
  pinMode(X2_LIMIT,INPUT_PULLUP);
  pinMode(Y2_LIMIT,INPUT_PULLUP);

  // 设置最大速度 (对于 LQR 速度控制很重要)
  // LQR 可能会要求较高的瞬时速度，这里设置一个物理允许的上限
  float max_speed_steps = DEFAULT_MAX_SPEED_MM_S * steps_per_mm; // 例如 50mm/s
  stepperX1.setMaxSpeed(max_speed_steps);
  stepperY1.setMaxSpeed(max_speed_steps);
  stepperX2.setMaxSpeed(max_speed_steps);
  stepperY2.setMaxSpeed(max_speed_steps);

  // 加速度仅对 GOTO/IK 有效，VEL 模式下是瞬时速度
  stepperX1.setAcceleration(8000);
  stepperY1.setAcceleration(8000);
  stepperX2.setAcceleration(8000);
  stepperY2.setAcceleration(8000);

  myServo.attach(11); 
}

void loop() {
  // 1. 无阻塞且极速地处理串口输入
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      serialBuffer.trim();
      if (serialBuffer.length() > 0) {
        handleCommand(serialBuffer);
      }
      serialBuffer = "";
    } else {
      serialBuffer += c;
    }
  }

  // 2. 统一在此处驱动电机 (Non-blocking)
  if (velocity_mode) {
    checkVelocityTimeout();
    if (!stopRequested) {
    // 读取限位开关，如果触发则立刻停车并退出速度模式
    if (digitalRead(X1_LIMIT) == LOW || digitalRead(Y1_LIMIT) == LOW ||
        digitalRead(X2_LIMIT) == LOW || digitalRead(Y2_LIMIT) == LOW) {
        stopAllMotors();
        Serial.println("ERR: LIMIT SWITCH HIT IN VEL MODE");
        velocity_mode = false;
    } else {
        stepperX1.run();
        stepperY1.run();
        stepperX2.run();
        stepperY2.run();
    }
  }
  } 
  else {
    // 位置模式 (GOTO, IK, MOVE)
    if (!stopRequested) {
      stepperX1.run();
      stepperY1.run();
      stepperX2.run();
      stepperY2.run();

      // 如果当前正在追踪位置，且四个电机都已到达目标
      if (is_position_mode_running && 
          stepperX1.distanceToGo() == 0 && 
          stepperY1.distanceToGo() == 0 && 
          stepperX2.distanceToGo() == 0 && 
          stepperY2.distanceToGo() == 0) {
          
          is_position_mode_running = false; // 标记运动结束
          Serial.println("GOTO DONE");      // 回报上位机
      }
    }
  }
}
void checkVelocityTimeout() {
  if (millis() - last_vel_cmd_time > VEL_TIMEOUT) {
    if (!stopRequested) { 

        stepperX1.stop();
        stepperY1.stop();
        stepperX2.stop();
        stepperY2.stop();
        Serial.println("ERR: VEL TIMEOUT");
    }
    velocity_mode = false;
  }
}


void checkSerialForStop() {
    static String stopBuffer = ""; 
    while (Serial.available()) {
        char c = Serial.peek(); 
        c = Serial.read(); 
        if (c == '\n') {
            stopBuffer.trim();
            if (stopBuffer.indexOf("STOP") != -1) {
                stopRequested = true;
            }
            stopBuffer = ""; 
        } else {
             if(stopBuffer.length() < 20) stopBuffer += c;
        }
    }
}


void handleCommand(String cmd) {
    cmd.trim();
    if (cmd.length() == 0) return;

    // STOP 具有最高优先级，瞬间打断一切
    int stopIdx = cmd.indexOf("STOP");
    if (stopIdx != -1) {
        stopRequested = true;
        stopAllMotors();
        return;
    }

    int homeIdx = cmd.indexOf("HOME");
    if (homeIdx != -1) {
        Serial.println("收到指令: HOME");
        stopRequested = false; 
        homeAllAxes();
        return; 
    }

  if (cmd.startsWith("GOTO")) {
    handleGotoCommand(cmd);
    return;
  }
  
  if (cmd.startsWith("VEL")) {
        handleVelCommand(cmd);
        return;
  }

  if (cmd.startsWith("IK")) {
    velocity_mode = false;
    cmd = cmd.substring(2);
    cmd.trim();
    float values[6];
    int idx = 0;
    int lastPos = 0;
    while (idx < 6) {
      int spacePos = cmd.indexOf(' ', lastPos);
      String numStr;
      if (spacePos == -1) numStr = cmd.substring(lastPos);
      else numStr = cmd.substring(lastPos, spacePos);
      
      numStr.trim();
      if (numStr.length() > 0) {
        values[idx] = numStr.toFloat();
        idx++;
      }
      if (spacePos == -1) break;
      lastPos = spacePos + 1;
    }
    if (idx == 6) {
      vector3 P, n;
      P.set(values[0], values[1], values[2]);
      n.set(values[3], values[4], values[5]);
      if (fabs(n.vz) < 1e-6) {
        Serial.println("IK参数错误：n.vz为0");
        return;
      }

      points result = IK(P, n); 

      if (result.P1.vx < LIMIT_MIN || result.P1.vx > LIMIT_MAX ||
          result.P1.vy < LIMIT_MIN || result.P1.vy > LIMIT_MAX ||
          result.P2.vx < LIMIT_MIN || result.P2.vx > LIMIT_MAX ||
          result.P2.vy < LIMIT_MIN || result.P2.vy > LIMIT_MAX) {
        Serial.println("超出限位范围");
        return;
      }

      digitalWrite(X1_EN,LOW);
      digitalWrite(Y1_EN,LOW);
      digitalWrite(X2_EN,LOW);
      digitalWrite(Y2_EN,LOW);

      float default_speed = DEFAULT_MAX_SPEED_MM_S * steps_per_mm;
      stepperX1.setMaxSpeed(default_speed);
      stepperY1.setMaxSpeed(default_speed);
      stepperX2.setMaxSpeed(default_speed);
      stepperY2.setMaxSpeed(default_speed);

      long x1_steps = result.P1.vx * steps_per_mm;
      long y1_steps = result.P1.vy * steps_per_mm;
      long x2_steps = result.P2.vx * steps_per_mm;
      long y2_steps = result.P2.vy * steps_per_mm;
      
      stepperX1.moveTo(-x1_steps);
      stepperY1.moveTo(-y1_steps);
      stepperX2.moveTo(-x2_steps);
      stepperY2.moveTo(-y2_steps);
      
      P1_x = result.P1.vx;
      P1_y = result.P1.vy;
      P2_x = result.P2.vx;
      P2_y = result.P2.vy;
      
      Serial.println("P1:" + String(P1_x) + "," + String(P1_y) + ",0|P2:" + String(P2_x) + "," + String(P2_y) + ",30");
      
      // [关键修改] 启动追踪，让主 loop() 去判断并打印 DONE
      is_position_mode_running = true;
    }
  }

  if (cmd.startsWith("MOVE")) {
    velocity_mode = false;
    cmd = cmd.substring(4);
    cmd.trim();
    int spaceIdx = cmd.indexOf(' ');
    if (spaceIdx > 0) {
      String axis = cmd.substring(0, spaceIdx);
      String posStr = cmd.substring(spaceIdx + 1);
      float pos = posStr.toFloat();
      moveAxis(axis, pos); 
      Serial.print(axis); Serial.print(" -> "); Serial.println(pos);
    } 
  }

  if (cmd.startsWith("PUSH")) {
    cmd = cmd.substring(4);
    cmd.trim();
    float dist = cmd.toFloat();
    push(dist);
  }
}

void checkEmergencyStopInHoming() {
  if (Serial.available()) {
    String peekStr = Serial.readStringUntil('\n');
    peekStr.trim();
    if (peekStr.indexOf("STOP") != -1) {
      stopRequested = true;
    }
  }
}

void homeAllAxes() {
  velocity_mode = false;
  is_position_mode_running = false;

  digitalWrite(X1_EN,LOW);
  digitalWrite(Y1_EN,LOW);
  digitalWrite(X2_EN,LOW);
  digitalWrite(Y2_EN,LOW);
  
  stepperX1.setMaxSpeed(4800); stepperX1.setSpeed(-2000);
  stepperY1.setMaxSpeed(4800); stepperY1.setSpeed(-2000);
  stepperX2.setMaxSpeed(4800); stepperX2.setSpeed(-2000);
  stepperY2.setMaxSpeed(4800); stepperY2.setSpeed(-2000);

  bool x1_homed = false, y1_homed = false, x2_homed = false, y2_homed = false;

  while (!(x1_homed && y1_homed && x2_homed && y2_homed)) {
    checkEmergencyStopInHoming(); 
    if (stopRequested) { stopAllMotors(); return; }

    if (!x1_homed) { stepperX1.runSpeed(); if (digitalRead(X1_LIMIT) == LOW) x1_homed = true; }
    if (!y1_homed) { stepperY1.runSpeed(); if (digitalRead(Y1_LIMIT) == LOW) y1_homed = true; }
    if (!x2_homed) { stepperX2.runSpeed(); if (digitalRead(X2_LIMIT) == LOW) x2_homed = true; }
    if (!y2_homed) { stepperY2.runSpeed(); if (digitalRead(Y2_LIMIT) == LOW) y2_homed = true; }
    yield(); 
  }

  long backoff_steps_local = (long)(backoff_mm * steps_per_mm);
  stepperX1.move(backoff_steps_local); 
  stepperY1.move(backoff_steps_local);
  stepperX2.move(backoff_steps_local);
  stepperY2.move(backoff_steps_local);
  
  while (stepperX1.distanceToGo() != 0 || stepperY1.distanceToGo() != 0 ||
         stepperX2.distanceToGo() != 0 || stepperY2.distanceToGo() != 0) {
    checkEmergencyStopInHoming(); 
    if (stopRequested) { stopAllMotors(); return; }

    stepperX1.run();
    stepperY1.run();
    stepperX2.run();
    stepperY2.run();
    yield();
  }

  stepperX1.setCurrentPosition(0);
  stepperY1.setCurrentPosition(0);
  stepperX2.setCurrentPosition(0);
  stepperY2.setCurrentPosition(0);

  P1_x = 0; P1_y = 0; P2_x = 0; P2_y = 0;
  Serial.println("P1:0,0,0|P2:0,0,30");
  Serial.println("HOMING DONE");

  float max_speed_steps = 1.0 * steps_per_mm; 
  stepperX1.setMaxSpeed(max_speed_steps);
  stepperY1.setMaxSpeed(max_speed_steps);
  stepperX2.setMaxSpeed(max_speed_steps);
  stepperY2.setMaxSpeed(max_speed_steps);
}

void moveAxis(const String& axis, float pos_mm) {
    digitalWrite(X1_EN,LOW);
    digitalWrite(Y1_EN,LOW);
    digitalWrite(X2_EN,LOW);
    digitalWrite(Y2_EN,LOW);

    float next_P1_x = P1_x, next_P1_y = P1_y, next_P2_x = P2_x, next_P2_y = P2_y;
    if (axis == "X1") next_P1_x += pos_mm;
    else if (axis == "Y1") next_P1_y += pos_mm;
    else if (axis == "X2") next_P2_x += pos_mm;
    else if (axis == "Y2") next_P2_y += pos_mm;

    if (next_P1_x < LIMIT_MIN || next_P1_x > LIMIT_MAX ||
        next_P1_y < LIMIT_MIN || next_P1_y > LIMIT_MAX ||
        next_P2_x < LIMIT_MIN || next_P2_x > LIMIT_MAX ||
        next_P2_y < LIMIT_MIN || next_P2_y > LIMIT_MAX) {
        Serial.println("超出限位范围");
        return;
    }
    
    long steps = pos_mm * steps_per_mm;
    
    if (axis == "X1") { stepperX1.move(-steps); P1_x += pos_mm; }
    else if (axis == "Y1") { stepperY1.move(-steps); P1_y += pos_mm; }
    else if (axis == "X2") { stepperX2.move(-steps); P2_x += pos_mm; }
    else if (axis == "Y2") { stepperY2.move(-steps); P2_y += pos_mm; }

    Serial.print("P1: ");
    Serial.print(P1_x); Serial.print(","); Serial.print(P1_y); Serial.print(",0|");
    Serial.print("P2: ");
    Serial.print(P2_x); Serial.print(","); Serial.print(P2_y); Serial.println(",30");
    
    is_position_mode_running = true;
}

void handleVelCommand(String cmd) {
    cmd.remove(0, 3);
    cmd.trim();

    velocity_mode = true;
    is_position_mode_running = false; 
    stopRequested = false;
    last_vel_cmd_time = millis(); 

    // 唤醒所有电机
    digitalWrite(X1_EN, LOW);
    digitalWrite(Y1_EN, LOW);
    digitalWrite(X2_EN, LOW);
    digitalWrite(Y2_EN, LOW);

    char cmdBuffer[128];
    cmd.toCharArray(cmdBuffer, sizeof(cmdBuffer));
    char* part = strtok(cmdBuffer, " ");
    
    while (part != NULL) {
        String axis = part;
        part = strtok(NULL, " ");
        if (part == NULL) break;
        
        float speed_mm_s = atof(part);
        float speed_steps = -(speed_mm_s * steps_per_mm);

        // 获取对应的电机指针
        AccelStepper* stepper = nullptr;
        if (axis.equalsIgnoreCase("X1")) stepper = &stepperX1;
        else if (axis.equalsIgnoreCase("Y1")) stepper = &stepperY1;
        else if (axis.equalsIgnoreCase("X2")) stepper = &stepperX2;
        else if (axis.equalsIgnoreCase("Y2")) stepper = &stepperY2;

        if (stepper) {
           
            if (abs(speed_steps) < 5.0f) { 
                // 如果请求的速度接近 0，则调用 stop() 触发带加速度的平滑刹车
                stepper->stop(); 
            } else {
                // 限制最高运行速度为上位机下发的速度
                stepper->setMaxSpeed(abs(speed_steps));
                // 虚拟目标设定为正负 10 亿步 (让电机永远跑不到终点，从而保持设定的最高速度巡航)
                long dummy_target = (speed_steps > 0) ? 1000000000 : -1000000000;
                stepper->moveTo(dummy_target);
            }
        }

        part = strtok(NULL, " ");
    }
}

//处理多轴运动函数
void handleGotoCommand(String cmd) {
    velocity_mode = false; 

    cmd.remove(0, 4);
    cmd.trim();

    float target_x1 = NAN, target_y1 = NAN, target_x2 = NAN, target_y2 = NAN;

    char cmdBuffer[128];
    cmd.toCharArray(cmdBuffer, sizeof(cmdBuffer));
    
    char* part = strtok(cmdBuffer, " ");
    while (part != NULL) {
        String axis = part;
        part = strtok(NULL, " ");
        if (part == NULL) break;
        
        float val = atof(part);
        if (axis.equalsIgnoreCase("X1")) target_x1 = val;
        else if (axis.equalsIgnoreCase("Y1")) target_y1 = val;
        else if (axis.equalsIgnoreCase("X2")) target_x2 = val;
        else if (axis.equalsIgnoreCase("Y2")) target_y2 = val;

        part = strtok(NULL, " ");
    }
    
    if ((!isnan(target_x1) && (target_x1 < LIMIT_MIN || target_x1 > LIMIT_MAX)) ||
        (!isnan(target_y1) && (target_y1 < LIMIT_MIN || target_y1 > LIMIT_MAX)) ||
        (!isnan(target_x2) && (target_x2 < LIMIT_MIN || target_x2 > LIMIT_MAX)) ||
        (!isnan(target_y2) && (target_y2 < LIMIT_MIN || target_y2 > LIMIT_MAX))) {
        Serial.println("ERR: GOTO Target out of bounds!");
        return; 
    }

    digitalWrite(X1_EN, LOW);
    digitalWrite(Y1_EN, LOW);
    digitalWrite(X2_EN, LOW);
    digitalWrite(Y2_EN, LOW);

    float default_speed = DEFAULT_MAX_SPEED_MM_S * steps_per_mm;
    stepperX1.setMaxSpeed(default_speed);
    stepperY1.setMaxSpeed(default_speed);
    stepperX2.setMaxSpeed(default_speed);
    stepperY2.setMaxSpeed(default_speed);

    // [核心修改] 仅仅是调用 moveTo 设定新目标，绝不在此处使用 while 循环死等
    if (!isnan(target_x1)) stepperX1.moveTo(-target_x1 * steps_per_mm);
    if (!isnan(target_y1)) stepperY1.moveTo(-target_y1 * steps_per_mm);
    if (!isnan(target_x2)) stepperX2.moveTo(-target_x2 * steps_per_mm);
    if (!isnan(target_y2)) stepperY2.moveTo(-target_y2 * steps_per_mm);

    if (!isnan(target_x1)) P1_x = target_x1;
    if (!isnan(target_y1)) P1_y = target_y1;
    if (!isnan(target_x2)) P2_x = target_x2;
    if (!isnan(target_y2)) P2_y = target_y2;

    // [核心修改] 将标志位置为 true，交给主 loop 去运行并在到位时打印 DONE
    is_position_mode_running = true;
}

void stopAllMotors() {
    is_position_mode_running = false;
    velocity_mode = false;

    stepperX1.stop();
    stepperY1.stop();
    stepperX2.stop();
    stepperY2.stop();

    stepperX1.setCurrentPosition(stepperX1.currentPosition());
    stepperY1.setCurrentPosition(stepperY1.currentPosition());
    stepperX2.setCurrentPosition(stepperX2.currentPosition());
    stepperY2.setCurrentPosition(stepperY2.currentPosition());

    digitalWrite(X1_EN,HIGH);
    digitalWrite(Y1_EN,HIGH);
    digitalWrite(X2_EN,HIGH);
    digitalWrite(Y2_EN,HIGH);

    Serial.println("STOP");
    stopRequested = false;
}


const float PUSH_MAX_TRAVEL = 60.0f; 
void push(float distance_mm) {

    if (distance_mm < 0) distance_mm = 0;
    if (distance_mm > PUSH_MAX_TRAVEL) distance_mm = PUSH_MAX_TRAVEL;

    float angle = (distance_mm / PUSH_MAX_TRAVEL) * 180.0f;
    if (angle < 0) angle = 0;
    if (angle > 180) angle = 180;
    myServo.write(angle);
    Serial.print("PUSH: 舵机转到 ");
    Serial.print(angle);
    Serial.print("°，齿条移动 ");
    Serial.print(distance_mm);
    Serial.println(" mm");
}


points IK(vector3 P, vector3 n) {

	points result;
	n = n.normal();
	float p, q;
	p = -P.vz / n.vz;
	q = (30 - P.vz) / n.vz;
	float x1, y1, x2, y2;
	x1 = P.vx + n.vx * p;
	y1 = P.vy + n.vy * p;
	x2 = P.vx + n.vx * q;
	y2 = P.vy + n.vy * q;
	result.set(x1, y1, x2, y2);
	return result;
}

matrix4 calculateT_CD(float x1, float y1, float x2, float y2) {
	matrix4 T_CD;
	float d_x = x1 - x2;
	float d_y = y1 - y2;
	float D_squared = d_x * d_x + d_y * d_y + 30 * 30;
    if (D_squared < 1e-9) { 
        // 返回单位矩阵
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) T_CD.m[i][j] = (i==j) ? 1.0 : 0.0;
        return T_CD;
    }
	float D = sqrt(D_squared);

	float a = d_x / D;
	float b = d_y / D;
	float c = 30 / D;
	float theta = acos(c);
	
  float D2_squared = a * a + b * b;
	// [已修复] 增加除零保护
    if (D2_squared < 1e-9) { 
        // x1=x2, y1=y2, 此时 D2=0, 无旋转
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) T_CD.m[i][j] = (i==j) ? 1.0 : 0.0;
        return T_CD;
    }
  float D2 = sqrt(D2_squared);

	float out[16];

	out[0] = (b * b + a * a * cos(theta)) / (D2_squared); // 使用 D2_squared 避免 D2*D2
	out[1] = ((cos(theta) - 1) * a * b) / (D2_squared);
	out[2] = -(a * sin(theta)) / D2;
	out[3] = 0;
	out[4] = ((cos(theta) - 1) * a * b) / (D2_squared);
	out[5] = (a * a + b * b * cos(theta)) / (D2_squared);
	out[6] = -(b * sin(theta)) / D2;
	out[7] = 0;
	out[8] = (a * sin(theta)) / D2;
	out[9] = (b * sin(theta)) / D2;
	out[10] = cos(theta);
	out[11] = 0;
	out[12] = 0;
	out[13] = 0;
	out[14] = 0;
	out[15] = 1;

	for (int i = 0; i < 4; ++i) {
		for (int j = 0; j < 4; ++j) {
			T_CD.m[i][j] = out[i * 4 + j];
		}
	}
	return T_CD;
}