#include "pch.h"
#include "starmath.hpp"

template<typename T, unsigned S>
void expectEqualVector(star::vec<T, S> v1, star::vec<T, S> v2) {
	for (unsigned x = 0; x < S; ++x)
		EXPECT_EQ(v1[x], v2[x]);
}

template<unsigned S>
void expectEqualVector(star::vec<float, S> v1, star::vec<float, S> v2) {
	for (unsigned x = 0; x < S; ++x)
		EXPECT_NEAR(v1[x], v2[x], FLOAT_ERROR);
}

template<typename T, unsigned S>
void expectEqualMatrix(star::mat<T, S> m1, star::mat<T, S> m2) {
	for (unsigned x = 0; x < S; ++x)
		for (unsigned y = 0; y < S; ++y)
			EXPECT_EQ(m1[x][y], m2[x][y]);
}

template<unsigned S>
void expectEqualMatrix(star::mat<float, S> m1, star::mat<float, S> m2) {
	for (unsigned x = 0; x < S; ++x) {
		for (unsigned y = 0; y < S; ++y) {
			EXPECT_NEAR(m1[x][y], m2[x][y], FLOAT_ERROR);
		}
	}
}

TEST(Matrix4, Multiplication) {
	star::mat4 a = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
	star::mat4 b = { 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 };
	star::mat4 c = a * b;

	expectEqualMatrix(c, { 538, 612, 686, 760, 650, 740, 830, 920, 762, 868, 974, 1080, 874, 996, 1118, 1240 });
}

TEST(Matrix4, MultiplicationVec4) {
	star::mat4 a = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
	star::vec4 b = { 17, 18, 19, 20 };
	star::vec4 c = a * b;
	star::vec4 d = b * a;

	expectEqualVector(c, { 538, 612, 686,  760 });
	expectEqualVector(d, { 190, 486, 782, 1078 });
}

TEST(Matrix4, Transpose) {
	star::mat4 a = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
	star::mat4 b = star::transpose(a);

	expectEqualMatrix(b, star::mat4(1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 4, 8, 12, 16));
}

TEST(Matrix4, Determinant) {
	star::mat4 a = { 1, 1, 4, 5, 3, 3, 3, 2, 5, 1, 9, 0, 9, 7, 7, 9 };
	float b = star::determinant(a);

	EXPECT_NEAR(b, -376.0f, FLOAT_ERROR);
}

TEST(Matrix4, Inverse) {
	star::mat4 a = { 1, 1, 4, 5, 3, 3, 3, 2, 5, 1, 9, 0, 9, 7, 7, 9 };
	star::mat4 b = star::inverse(a);

	expectEqualMatrix(b, star::mat4(
		-13.0f / 47.0f, -5.0f / 8.0f, 39.0f / 376.0f, 55.0f / 188.0f,
		2.0f / 47.0f, 7.0f / 8.0f, -53.0f / 376.0f, -41.0f / 188.0f,
		7.0f / 47.0f, 1.0f / 4.0f, 13.0f / 188.0f, -13.0f / 94.0f,
		6.0f / 47.0f, -1.0f / 4.0f, -9.0f / 188.0f, 9.0f / 94.0f
	));
}

// Mat3
TEST(Matrix3, Multiplication) {
	star::mat3 a = star::mat3(1, 2, 3, 4, 5, 6, 7, 8, 9);
	star::mat3 b = star::mat3(10, 11, 12, 13, 14, 15, 16, 17, 18);
	star::mat3 c = a * b;

	expectEqualMatrix(c, { 138, 171, 204, 174, 216, 258, 210, 261, 312 });
}

TEST(Matrix3, MultiplicationVec3) {
	star::mat3 a = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
	star::vec3 b = { 10, 11, 12 };
	star::vec3 c = a * b;
	star::vec3 d = b * a;

	expectEqualVector(c, { 138, 171, 204 });
	expectEqualVector(d, { 68, 167, 266 });
}

TEST(Matrix3, Transpose) {
	star::mat3 a = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
	star::mat3 b = star::transpose(a);

	expectEqualMatrix(b, star::mat3(1, 4, 7, 2, 5, 8, 3, 6, 9));
}

TEST(Matrix3, Determinant) {
	star::mat3 a = { 1, 1, 4, 3, 3, 3, 5, 1, 9 };
	float b = star::determinant(a);

	EXPECT_NEAR(b, -36.0f, FLOAT_ERROR);
}

TEST(Matrix3, Inverse) {
	star::mat3 a = { 1, 1, 4, 3, 3, 3, 5, 1, 9 };
	star::mat3 b = star::inverse(a);

	expectEqualMatrix(b, star::mat3(
		-2.0f / 3.0f, 5.0f / 36.0f, 1.0f / 4.0f,
		1.0f / 3.0f, 11.0f / 36.0f, -1.0f / 4.0f,
		1.0f / 3.0f, -1.0f / 9.0f, 0.0f
	));
}

TEST(Vector3, Dot) {
	star::vec3 a = { 1, 2, 3 };
	star::vec3 b = { 4, 5, 6 };
	float c = star::dot(a, b);
	EXPECT_NEAR(c, 32.0f, FLOAT_ERROR);
}

TEST(Vector3, Length) {
	star::vec3 a = { 1, 2, 3 };
	float c = star::length(a);
	EXPECT_NEAR(c, 3.7416573f, FLOAT_ERROR);
}

TEST(Vector3, Distance) {
	star::vec3 a = { 1, 2, 3 };
	star::vec3 b = { 4, 5, 6 };
	float c = star::distance(a, b);
	EXPECT_NEAR(c, 5.196152422f, FLOAT_ERROR);
	EXPECT_NEAR(c, star::length(a - b), FLOAT_ERROR);
}

TEST(Vector3, Normalize) {
	star::vec3 a = { 1, 2, 3 };
	star::vec3 b = star::normalize(a);
	expectEqualVector(b, star::vec3(0.267261f, 0.534522f, 0.801784f));
}

TEST(Vector4, Dot) {
	star::vec4 a = { 1, 2, 3, 4 };
	star::vec4 b = { 5, 6, 7, 8 };
	float c = star::dot(a, b);
	EXPECT_NEAR(c, 70.0f, FLOAT_ERROR);
}

TEST(Vector4, Length) {
	star::vec4 a = { 1, 2, 3, 4 };
	float c = star::length(a);
	EXPECT_NEAR(c, 5.4772255f, FLOAT_ERROR);
}

TEST(Vector4, Distance) {
	star::vec4 a = { 1, 2, 3, 4 };
	star::vec4 b = { 5, 6, 7, 8 };
	float c = star::distance(a, b);
	EXPECT_NEAR(c, 8.0f, FLOAT_ERROR);
	EXPECT_NEAR(c, star::length(a - b), FLOAT_ERROR);
}

TEST(Vector4, Normalize) {
	star::vec4 a = { 1, 2, 3, 4 };
	star::vec4 b = star::normalize(a);
	expectEqualVector(b, star::vec4(0.182574f, 0.365148f, 0.5477225f, 0.7302967f));
}