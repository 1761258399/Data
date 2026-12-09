#include <Arduino.h>
struct vector3 {
	float vx, vy, vz;

	void set(float x, float y, float z) {
		vx = x; vy = y; vz = z;
	}

	vector3& normal() {
		float D = sqrt(vx * vx + vy * vy + vz * vz);
		vx /= D;
		vy /= D;
		vz /= D;
		return *this;
	}

	vector3 operator+(const vector3& b)const {
		vector3 T;
		T.vx = this->vx + b.vx;
		T.vy = this->vy + b.vy;
		T.vz = this->vz + b.vz;
		return T;
	}
	vector3 operator-(const vector3& b)const {
		vector3 T;
		T.vx = this->vx - b.vx;
		T.vy = this->vy - b.vy;
		T.vz = this->vz - b.vz;
		return T;
	}

	

};

struct vector4 {
	float vx, vy, vz, vw;

	void set(float x, float y, float z,float w) {
		vx = x; vy = y; vz = z; vw = w;
	}

	vector3 get3(){
		vector3 res;
		res.vx = this->vx;
		res.vy = this->vy;
		res.vz = this->vz;
		return res;
	}
};

struct matrix3 {
	float m[3][3];

	void set(const float val[3][3]) {
		for (int i = 0; i < 3; ++i) {
			for (int j = 0; j < 3; ++j) {
				m[i][j] = val[i][j];
			}
		}
	}

	matrix3 operator/(const matrix3& b)const {
		matrix3 T;
		T = this->inverse() * b;
		return T;
	}

	matrix3 operator*(const matrix3& b)const {
		matrix3 result;
		for (int i = 0; i < 3; ++i) {
			for (int j = 0; j < 3; ++j) {
				result.m[i][j] = 0;
				for (int k = 0; k < 3; ++k) {
					result.m[i][j] += this->m[i][k] * b.m[k][j];
				}
			}
		}
		return result;
	}
	
	vector3 operator*(const vector3& v)const {
		vector3 result;
		result.vx = m[0][0] * v.vx + m[0][1] * v.vy + m[0][2] * v.vz ;
		result.vy = m[1][0] * v.vx + m[1][1] * v.vy + m[1][2] * v.vz ;
		result.vz = m[2][0] * v.vx + m[2][1] * v.vy + m[2][2] * v.vz ;
		return result;
	}

	matrix3 inverse() const {
		matrix3 inv;
		float det =
			m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
			m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
			m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

		if (det == 0.0f) {
			for (int i = 0; i < 3; ++i)
				for (int j = 0; j < 3; ++j)
					inv.m[i][j] = 0.0f;
			return inv;
		}

		

		float invDet = 1.0f / det;

		inv.m[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * invDet;
		inv.m[0][1] = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * invDet;
		inv.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * invDet;

		inv.m[1][0] = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * invDet;
		inv.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * invDet;
		inv.m[1][2] = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * invDet;

		inv.m[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * invDet;
		inv.m[2][1] = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * invDet;
		inv.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * invDet;

		return inv;
	}
	matrix3& normal() {
		vector3 x = { m[0][0], m[1][0], m[2][0] };
		vector3 y = { m[0][1], m[1][1], m[2][1] };
		vector3 z = { m[0][2], m[1][2], m[2][2] };

		float len_x = sqrt(x.vx * x.vx + x.vy * x.vy + x.vz * x.vz);
		x.vx /= len_x; x.vy /= len_x; x.vz /= len_x;

		float dot_xy = x.vx * y.vx + x.vy * y.vy + x.vz * y.vz;
		y.vx -= dot_xy * x.vx;
		y.vy -= dot_xy * x.vy;
		y.vz -= dot_xy * x.vz;
		float len_y = sqrt(y.vx * y.vx + y.vy * y.vy + y.vz * y.vz);
		y.vx /= len_y; y.vy /= len_y; y.vz /= len_y;

		z.vx = x.vy * y.vz - x.vz * y.vy;
		z.vy = x.vz * y.vx - x.vx * y.vz;
		z.vz = x.vx * y.vy - x.vy * y.vx;

		m[0][0] = x.vx; m[1][0] = x.vy; m[2][0] = x.vz;
		m[0][1] = y.vx; m[1][1] = y.vy; m[2][1] = y.vz;
		m[0][2] = z.vx; m[1][2] = z.vy; m[2][2] = z.vz;

		return *this;
	}

	
	
};

struct matrix4 {
	float m[4][4];

	void set(const float val[4][4]) {
		for (int i = 0; i < 4; ++i) {
			for (int j = 0; j < 4; ++j) {
				m[i][j] = val[i][j];
			}
		}
	}


	matrix4 operator*(const matrix4& b)const {
		matrix4 result;
		for (int i = 0; i < 4; ++i) {
			for (int j = 0; j < 4; ++j) {
				result.m[i][j] = 0;
				for (int k = 0; k < 4; ++k) {
					result.m[i][j] += this->m[i][k] * b.m[k][j];
				}
			}
		}
		return result;
	}

	vector4 operator*(const vector4& v)const {
		vector4 result;
		result.vx = m[0][0] * v.vx + m[0][1] * v.vy + m[0][2] * v.vz + m[0][3] * v.vw;
		result.vy = m[1][0] * v.vx + m[1][1] * v.vy + m[1][2] * v.vz + m[1][3] * v.vw;
		result.vz = m[2][0] * v.vx + m[2][1] * v.vy + m[2][2] * v.vz + m[2][3] * v.vw;
		result.vw = m[3][0] * v.vx + m[3][1] * v.vy + m[3][2] * v.vz + m[3][3] * v.vw;
		return result;

	}

	vector3 operator*(const vector3& v)const {
		vector3 result;
		result.vx = m[0][0] * v.vx + m[0][1] * v.vy + m[0][2] * v.vz + m[0][3];
		result.vy = m[1][0] * v.vx + m[1][1] * v.vy + m[1][2] * v.vz + m[1][3];
		result.vz = m[2][0] * v.vx + m[2][1] * v.vy + m[2][2] * v.vz + m[2][3];
		return result;

	}

	matrix4 inverse() const {
		matrix4 inv;

		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
				inv.m[i][j] = this->m[j][i];

		for (int i = 0; i < 3; ++i) {
			float t = 0;
			for (int j = 0; j < 3; ++j)
				t += -this->m[j][i] * this->m[j][3];
			inv.m[i][3] = t;
		}

		for (int j = 0; j < 3; ++j) inv.m[3][j] = 0;
		inv.m[3][3] = 1;
		return inv;
	}

	matrix3 getR()const {
		matrix3 R;
		for (int i = 0; i < 3; ++i) {
			for (int j = 0; j < 3; ++j) {
				R.m[i][j] = this->m[i][j];
			}
		}
		return R;
	}

	vector3 getT()const {
		vector3 T;
		T.vx = this->m[0][3];
		T.vy = this->m[1][3];
		T.vz = this->m[2][3];
		return T;
	}

	vector3 getn()const {
		vector3 n;
		n.vx = this->m[0][2];
		n.vy = this->m[1][2];
		n.vz = this->m[2][2];
		return n;
	}

	matrix4& normal() {

		vector3 x = { m[0][0], m[1][0], m[2][0] };
		vector3 y = { m[0][1], m[1][1], m[2][1] };
		vector3 z = { m[0][2], m[1][2], m[2][2] };


		float len_x = sqrt(x.vx * x.vx + x.vy * x.vy + x.vz * x.vz);
		x.vx /= len_x; x.vy /= len_x; x.vz /= len_x;

		float dot_xy = x.vx * y.vx + x.vy * y.vy + x.vz * y.vz;
		y.vx -= dot_xy * x.vx;
		y.vy -= dot_xy * x.vy;
		y.vz -= dot_xy * x.vz;
		float len_y = sqrt(y.vx * y.vx + y.vy * y.vy + y.vz * y.vz);
		y.vx /= len_y; y.vy /= len_y; y.vz /= len_y;

		z.vx = x.vy * y.vz - x.vz * y.vy;
		z.vy = x.vz * y.vx - x.vx * y.vz;
		z.vz = x.vx * y.vy - x.vy * y.vx;


		m[0][0] = x.vx; m[1][0] = x.vy; m[2][0] = x.vz;
		m[0][1] = y.vx; m[1][1] = y.vy; m[2][1] = y.vz;
		m[0][2] = z.vx; m[1][2] = z.vy; m[2][2] = z.vz;


		m[3][0] = 0;
		m[3][1] = 0;
		m[3][2] = 0;
		m[3][3] = 1;
		return *this;
	}
};

struct points {
	vector3 P1;
	vector3 P2;
	void set(float x1, float y1, float x2, float y2) {
		P1.vx = x1;
		P1.vy = y1;
		P1.vz = 0;
		P2.vx = x2;
		P2.vy = y2;
		P2.vz = 30;
	}
};