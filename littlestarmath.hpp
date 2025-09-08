#pragma once

// Force inline all the functions in the library
//#define STAR_FORCE_INLINE

#ifdef __CUDACC__

#ifdef STAR_FORCE_INLINE
#define STAR_FUNCTION __device__ __host__ __forceinline__
#else
#define STAR_FUNCTION __device__ __host__ inline
#endif

#include <cuda_runtime.h>

#else

#ifdef STAR_FORCE_INLINE
#ifdef _MSC_VER
#define STAR_FUNCTION __forceinline
#else
#define STAR_FUNCTION inline
#endif
#else
#define STAR_FUNCTION inline
#endif

#include <cmath>

#endif

namespace star {

	constexpr float Pi = 3.14159265359f;
	constexpr float Tau = 6.28318530718f;
	constexpr float E = 2.71828182845f;
	constexpr float GoldenRatio = 1.61803398874f;
	constexpr float Sqrt2 = 1.41421356237f;
	constexpr float Sqrt3 = 1.73205080757f;
	constexpr float Sqrt5 = 2.23606797749f;
	constexpr float RadToDeg = 57.2957795131f;
	constexpr float DegToRad = 0.01745329251f;

	template<typename T, unsigned S> class vec_base;
	template<typename T, unsigned S> class mat_base;

	template<typename T>
	class vec_base<T, 2> {
	public:
		constexpr vec_base() noexcept = default;
		STAR_FUNCTION constexpr explicit vec_base(T value) noexcept : x(value), y(value) {}
		STAR_FUNCTION constexpr vec_base(T x, T y) noexcept : x(x), y(y) {}
		template<typename T2> STAR_FUNCTION constexpr explicit vec_base(vec_base<T2, 2> other) noexcept : x(T(other.x)), y(T(other.y)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit vec_base(vec_base<T2, 3> other) noexcept : x(T(other.x)), y(T(other.y)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit vec_base(vec_base<T2, 4> other) noexcept : x(T(other.x)), y(T(other.y)) {}

	public:
		T x, y;
	};

	template<typename T>
	class vec_base<T, 3> {
	public:
		constexpr vec_base() noexcept = default;
		STAR_FUNCTION constexpr explicit vec_base(T value) noexcept : x(value), y(value), z(value) {}
		STAR_FUNCTION constexpr vec_base(T x, T y, T z) noexcept : x(x), y(y), z(z) {}
		STAR_FUNCTION constexpr vec_base(const vec_base<T, 2>& xy, T z) noexcept : x(xy.x), y(xy.y), z(z) {}
		STAR_FUNCTION constexpr vec_base(T x, const vec_base<T, 2>& yz) noexcept : x(x), y(yz.x), z(yz.z) {}
		template<typename T2> STAR_FUNCTION constexpr explicit vec_base(vec_base<T2, 3> other) noexcept : x(T(other.x)), y(T(other.y)), z(T(other.z)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit vec_base(vec_base<T2, 4> other) noexcept : x(T(other.x)), y(T(other.y)), z(T(other.z)) {}

	public:
		T x, y, z;
	};

	template<typename T>
	class vec_base<T, 4> {
	public:
		constexpr vec_base() noexcept = default;
		STAR_FUNCTION constexpr explicit vec_base(T value) noexcept : x(value), y(value), z(value), w(value) {}
		STAR_FUNCTION constexpr vec_base(T x, T y, T z, T w) noexcept : x(x), y(y), z(z), w(w) {}
		STAR_FUNCTION constexpr vec_base(const vec_base<T, 3>& xyz, T w) noexcept : x(xyz.x), y(xyz.y), z(xyz.z), w(w) {}
		STAR_FUNCTION constexpr vec_base(T x, const vec_base<T, 3>& zyw) noexcept : x(x), y(zyw.x), z(zyw.y), w(zyw.z) {}
		STAR_FUNCTION constexpr vec_base(const vec_base<T, 2>& xy, const vec_base<T, 2>& zw) noexcept : x(xy.x), y(xy.y), z(zw.x), w(zw.y) {}
		STAR_FUNCTION constexpr vec_base(T x, T y, const vec_base<T, 2>& zw) noexcept : x(x), y(y), z(zw.x), w(zw.y) {}
		STAR_FUNCTION constexpr vec_base(T x, const vec_base<T, 2>& yz, T w) noexcept : x(x), y(yz.x), z(yz.y), w(w) {}
		STAR_FUNCTION constexpr vec_base(const vec_base<T, 2>& xy, T z, T w) noexcept : x(xy.x), y(xy.y), z(z), w(w) {}
		template<typename T2> STAR_FUNCTION constexpr explicit vec_base(vec_base<T2, 4> other) noexcept : x(T(other.x)), y(T(other.y)), z(T(other.z)), w(T(other.w)) {}

	public:
		T x, y, z, w;
	};

	template<typename T, unsigned S>
	class vec : public vec_base<T, S> {
	public:
		using value_type = T;
		using size_type = unsigned;
		using iterator = T*;
		using const_iterator = const T*;

	public:
		using vec_base<T, S>::vec_base;
		constexpr vec() noexcept = default;

	private:
		STAR_FUNCTION constexpr value_type* data() noexcept { return &this->x; }
		STAR_FUNCTION constexpr vec(vec_base<T, S> base) noexcept : vec_base<T, S>(base) {}
	};

	template<typename T>
	class mat_base<T, 2> {
	public:
		constexpr mat_base() noexcept = default;
		STAR_FUNCTION constexpr mat_base(T _00, T _01, T _10, T _11) noexcept : _00(_00), _01(_01), _10(_10), _11(_11) {}
		STAR_FUNCTION constexpr mat_base(vec<T, 2> col0, vec<T, 2> col1) noexcept : _00(col0.x), _01(col0.y), _10(col1.x), _11(col1.y) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 2>& other) noexcept : _00(T(other._00)), _10(T(other._10)), _01(T(other._01)), _11(T(other._11)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 3>& other) noexcept : _00(T(other._00)), _10(T(other._10)), _01(T(other._01)), _11(T(other._11)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 4>& other) noexcept : _00(T(other._00)), _10(T(other._10)), _01(T(other._01)), _11(T(other._11)) {}

		static STAR_FUNCTION constexpr mat_base<T, 2> identity() noexcept { return { T(1), T(0), T(0), T(1) }; }

	public:
		T _00, _01, _10, _11;
	};

	template<typename T>
	class mat_base<T, 3> {
	public:
		constexpr mat_base() noexcept = default;
		STAR_FUNCTION constexpr mat_base(T _00, T _01, T _02, T _10, T _11, T _12, T _20, T _21, T _22) noexcept : _00(_00), _01(_01), _02(_02), _10(_10), _11(_11), _12(_12), _20(_20), _21(_21), _22(_22) {}
		STAR_FUNCTION constexpr mat_base(vec<T, 3> col0, vec<T, 3> col1, vec<T, 3> col2) noexcept : _00(col0.x), _01(col0.y), _02(col0.z), _10(col1.x), _11(col1.y), _12(col1.z), _20(col2.x), _21(col2.y), _22(col2.z) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 2>& other) noexcept : _00(T(other._00)), _01(T(other._01)), _02(T(0)), _10(T(other._10)), _11(T(other._11)), _12(T(0)), _20(T(0)), _21(T(0)), _22(T(1)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 3>& other) noexcept : _00(T(other._00)), _01(T(other._01)), _02(T(other._02)), _10(T(other._10)), _11(T(other._11)), _12(T(other._12)), _20(T(other._20)), _21(T(other._21)), _22(T(other._22)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 4>& other) noexcept : _00(T(other._00)), _01(T(other._01)), _02(T(other._02)), _10(T(other._10)), _11(T(other._11)), _12(T(other._12)), _20(T(other._20)), _21(T(other._21)), _22(T(other._22)) {}

		static STAR_FUNCTION constexpr mat_base<T, 3> identity() noexcept { return { T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(1) }; }

	public:
		T _00, _01, _02, _10, _11, _12, _20, _21, _22;
	};

	template<typename T>
	class mat_base<T, 4> {
	public:
		constexpr mat_base() noexcept = default;
		STAR_FUNCTION constexpr mat_base(T _00, T _01, T _02, T _03, T _10, T _11, T _12, T _13, T _20, T _21, T _22, T _23, T _30, T _31, T _32, T _33) noexcept : _00(_00), _01(_01), _02(_02), _03(_03), _10(_10), _11(_11), _12(_12), _13(_13), _20(_20), _21(_21), _22(_22), _23(_23), _30(_30), _31(_31), _32(_32), _33(_33) {}
		STAR_FUNCTION constexpr mat_base(vec<T, 4> col0, vec<T, 4> col1, vec<T, 4> col2, vec<T, 4> col3) noexcept : _00(col0.x), _01(col0.y), _02(col0.z), _03(col0.w), _10(col1.x), _11(col1.y), _12(col1.z), _13(col1.w), _20(col2.x), _21(col2.y), _22(col2.z), _23(col2.w), _30(col3.x), _31(col3.y), _32(col3.z), _33(col3.w) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 2>& other) noexcept : _00(T(other._00)), _01(T(other._01)), _02(T(0)), _03(T(0)), _10(T(other._10)), _11(T(other._11)), _12(T(0)), _13(T(0)), _20(T(0)), _21(T(0)), _22(T(1)), _23(T(0)), _30(T(0)), _31(T(0)), _32(T(0)), _33(T(1)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 3>& other) noexcept : _00(T(other._00)), _01(T(other._01)), _02(T(other._02)), _03(T(0)), _10(T(other._10)), _11(T(other._11)), _12(T(other._12)), _13(T(0)), _20(T(other._20)), _21(T(other._21)), _22(T(other._22)), _23(T(0)), _30(T(0)), _31(T(0)), _32(T(0)), _33(T(1)) {}
		template<typename T2> STAR_FUNCTION constexpr explicit mat_base(const mat_base<T2, 4>& other) noexcept : _00(T(other._00)), _01(T(other._01)), _02(T(other._02)), _03(T(other._03)), _10(T(other._10)), _11(T(other._11)), _12(T(other._12)), _13(T(other._13)), _20(T(other._20)), _21(T(other._21)), _22(T(other._22)), _23(T(other._23)), _30(T(other._30)), _31(T(other._31)), _32(T(other._32)), _33(T(other._33)) {}

		static STAR_FUNCTION constexpr mat_base<T, 4> identity() noexcept { return { T(1), T(0), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(0), T(1) }; }

	public:
		T _00, _01, _02, _03, _10, _11, _12, _13, _20, _21, _22, _23, _30, _31, _32, _33;
	};

	template<typename T, unsigned S>
	class mat : public mat_base<T, S> {
	public:
		using value_type = T;
		using col_type = vec<T, S>;
		using size_type = unsigned;
		using iterator = T*;
		using const_iterator = const T*;

	public:
		using mat_base<T, S>::mat_base;
		constexpr mat() noexcept = default;

	private:
		STAR_FUNCTION constexpr mat(const mat_base<T, S>& base) noexcept : mat_base<T, S>(base) {}

	public:
		STAR_FUNCTION constexpr const value_type* data() const noexcept { return &this->_00; }
		STAR_FUNCTION constexpr static mat<T, S> identity() noexcept { return mat_base<T, S>::identity(); }
	};

	using vec2 = vec<float, 2>;
	using vec3 = vec<float, 3>;
	using vec4 = vec<float, 4>;
	using fvec2 = vec<float, 2>;
	using fvec3 = vec<float, 3>;
	using fvec4 = vec<float, 4>;
	using dvec2 = vec<double, 2>;
	using dvec3 = vec<double, 3>;
	using dvec4 = vec<double, 4>;
	using ivec2 = vec<int, 2>;
	using ivec3 = vec<int, 3>;
	using ivec4 = vec<int, 4>;
	using uvec2 = vec<unsigned, 2>;
	using uvec3 = vec<unsigned, 3>;
	using uvec4 = vec<unsigned, 4>;
	using bvec2 = vec<bool, 2>;
	using bvec3 = vec<bool, 3>;
	using bvec4 = vec<bool, 4>;

	using mat2 = mat<float, 2>;
	using mat3 = mat<float, 3>;
	using mat4 = mat<float, 4>;
	using fmat2 = mat<float, 2>;
	using fmat3 = mat<float, 3>;
	using fmat4 = mat<float, 4>;
	using dmat2 = mat<double, 2>;
	using dmat3 = mat<double, 3>;
	using dmat4 = mat<double, 4>;

	template<typename T> STAR_FUNCTION T trunc(T value) noexcept { return value; }
	template<typename T> STAR_FUNCTION T round(T value) noexcept { return value; }
	template<typename T> STAR_FUNCTION T floor(T value) noexcept { return value; }
	template<typename T> STAR_FUNCTION T ceil(T value) noexcept { return value; }
	template<> STAR_FUNCTION float trunc<float>(float value) noexcept { return std::trunc(value); }
	template<> STAR_FUNCTION float round<float>(float value) noexcept { return std::round(value); }
	template<> STAR_FUNCTION float floor<float>(float value) noexcept { return std::floor(value); }
	template<> STAR_FUNCTION float ceil<float>(float value) noexcept { return std::ceil(value); }
	template<> STAR_FUNCTION double trunc<double>(double value) noexcept { return std::trunc(value); }
	template<> STAR_FUNCTION double round<double>(double value) noexcept { return std::round(value); }
	template<> STAR_FUNCTION double floor<double>(double value) noexcept { return std::floor(value); }
	template<> STAR_FUNCTION double ceil<double>(double value) noexcept { return std::ceil(value); }

#ifdef __CUDACC__
	template<> STAR_FUNCTION long double trunc<long double>(long double value) noexcept { return NAN; }
	template<> STAR_FUNCTION long double round<long double>(long double value) noexcept { return NAN; }
	template<> STAR_FUNCTION long double floor<long double>(long double value) noexcept { return NAN; }
	template<> STAR_FUNCTION long double ceil<long double>(long double value) noexcept { return NAN; }
#else
	template<> STAR_FUNCTION long double trunc<long double>(long double value) noexcept { return std::trunc(value); }
	template<> STAR_FUNCTION long double round<long double>(long double value) noexcept { return std::round(value); }
	template<> STAR_FUNCTION long double floor<long double>(long double value) noexcept { return std::floor(value); }
	template<> STAR_FUNCTION long double ceil<long double>(long double value) noexcept { return std::ceil(value); }
#endif

	template<typename T> STAR_FUNCTION constexpr T min(T a, T b) noexcept { return a < b ? a : b; }
	template<typename T> STAR_FUNCTION constexpr T max(T a, T b) noexcept { return a > b ? a : b; }
	template<typename T> STAR_FUNCTION constexpr T clamp(T a, T min, T max) noexcept { return a < min ? min : (a > max ? max : a); }
	template<typename T> STAR_FUNCTION constexpr T clamp01(T a) noexcept { return a < T(0) ? T(0) : (a > T(1) ? T(1) : a); }
	template<typename T> STAR_FUNCTION constexpr T sign(T value) noexcept { return value < T(0) ? T(-1) : (value > T(0) ? T(1) : T(0)); }
	template<typename T> STAR_FUNCTION constexpr T sqr(T value) noexcept { return value * value; }
	template<typename T> STAR_FUNCTION constexpr T rcp(T value) noexcept { return T(1) / value; }
	template<typename T> STAR_FUNCTION T fract(T value) noexcept { return value - star::floor(value); }
	template<typename T> STAR_FUNCTION T mod(T a, T b) noexcept { return a - b * star::floor(a / b); }
	template<typename T> STAR_FUNCTION T abs(T value) noexcept { return std::abs(value); }
	template<typename T> STAR_FUNCTION T sqrt(T value) noexcept { return std::sqrt(value); }
	template<typename T> STAR_FUNCTION T rsqrt(T value) noexcept { return T(1) / std::sqrt(value); }
	template<typename T> STAR_FUNCTION T pow(T a, T b) noexcept { return std::pow(a, b); }
	template<typename T> STAR_FUNCTION T exp(T value) noexcept { return std::exp(value); }
	template<typename T> STAR_FUNCTION T ln(T value) noexcept { return std::log(value); }
	template<typename T> STAR_FUNCTION T sin(T value) noexcept { return std::sin(value); }
	template<typename T> STAR_FUNCTION T cos(T value) noexcept { return std::cos(value); }
	template<typename T> STAR_FUNCTION T tan(T value) noexcept { return std::tan(value); }
	template<typename T> STAR_FUNCTION T asin(T value) noexcept { return std::asin(value); }
	template<typename T> STAR_FUNCTION T acos(T value) noexcept { return std::acos(value); }
	template<typename T> STAR_FUNCTION T atan(T y, T x) noexcept { return std::atan2(y, x); }
	template<typename T> STAR_FUNCTION T atan(T value) noexcept { return std::atan(value); }
	template<typename T> STAR_FUNCTION T sinh(T value) noexcept { return std::sinh(value); }
	template<typename T> STAR_FUNCTION T cosh(T value) noexcept { return std::cosh(value); }
	template<typename T> STAR_FUNCTION T tanh(T value) noexcept { return std::tanh(value); }

#ifdef __CUDACC__
	template<> STAR_FUNCTION float rsqrt<float>(float value) noexcept { return ::rsqrtf(value); }
	template<> STAR_FUNCTION double rsqrt<double>(double value) noexcept { return ::rsqrt(value); }
#endif

	STAR_FUNCTION bool badFloat(float a) noexcept { return (*(unsigned*)(&a) & 0x7fffffff) >= 0x7f800000; }

	template<typename T> STAR_FUNCTION constexpr T lerp(T a, T b, T t) noexcept { return t * b + (T(1) - t) * a; }
	template<typename T, unsigned S> STAR_FUNCTION constexpr vec<T, S> lerp(vec<T, S> a, vec<T, S> b, T t) noexcept { return t * b + (T(1) - t) * a; }
	template<typename T, unsigned S> STAR_FUNCTION constexpr mat<T, S> lerp(mat<T, S> a, mat<T, S> b, T t) noexcept { return t * b + (T(1) - t) * a; }

	template<typename T> STAR_FUNCTION constexpr T min(T a, T b, T c) noexcept { return star::min(star::min(a, b), c); }
	template<typename T> STAR_FUNCTION constexpr T max(T a, T b, T c) noexcept { return star::max(star::max(a, b), c); }

	template<typename T> STAR_FUNCTION constexpr T dot(vec<T, 2> a, vec<T, 2> b) noexcept { return a.x * b.x + a.y * b.y; }
	template<typename T> STAR_FUNCTION constexpr T dot(vec<T, 3> a, vec<T, 3> b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
	template<typename T> STAR_FUNCTION constexpr T dot(vec<T, 4> a, vec<T, 4> b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

	template<typename T> STAR_FUNCTION T length(vec<T, 2> vec) noexcept { return star::sqrt(vec.x * vec.x + vec.y * vec.y); }
	template<typename T> STAR_FUNCTION T length(vec<T, 3> vec) noexcept { return star::sqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z); }
	template<typename T> STAR_FUNCTION T length(vec<T, 4> vec) noexcept { return star::sqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w); }

	template<typename T> STAR_FUNCTION T lengthSquared(vec<T, 2> vec) noexcept { return vec.x * vec.x + vec.y * vec.y; }
	template<typename T> STAR_FUNCTION T lengthSquared(vec<T, 3> vec) noexcept { return vec.x * vec.x + vec.y * vec.y + vec.z * vec.z; }
	template<typename T> STAR_FUNCTION T lengthSquared(vec<T, 4> vec) noexcept { return vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w; }

	template<typename T> STAR_FUNCTION T distance(vec<T, 2> a, vec<T, 2> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; return star::sqrt(dx * dx + dy * dy); }
	template<typename T> STAR_FUNCTION T distance(vec<T, 3> a, vec<T, 3> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; float dz = a.z - b.z; return star::sqrt(dx * dx + dy * dy + dz * dz); }
	template<typename T> STAR_FUNCTION T distance(vec<T, 4> a, vec<T, 4> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; float dz = a.z - b.z; float dw = a.w - b.w; return star::sqrt(dx * dx + dy * dy + dz * dz + dw * dw); }

	template<typename T> STAR_FUNCTION vec<T, 2> normalize(vec<T, 2> vec) noexcept { return vec * star::rsqrt(vec.x * vec.x + vec.y * vec.y); }
	template<typename T> STAR_FUNCTION vec<T, 3> normalize(vec<T, 3> vec) noexcept { return vec * star::rsqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z); }
	template<typename T> STAR_FUNCTION vec<T, 4> normalize(vec<T, 4> vec) noexcept { return vec * star::rsqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w); }

	template<typename T> STAR_FUNCTION constexpr vec<T, 3> cross(vec<T, 3> a, vec<T, 3> b) noexcept { return { a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - b.x * a.y }; }

	template<typename T> STAR_FUNCTION constexpr mat<T, 2> transpose(const mat<T, 2>& mat) noexcept { return { mat._00, mat._10, mat._01, mat._11 }; }
	template<typename T> STAR_FUNCTION constexpr mat<T, 3> transpose(const mat<T, 3>& mat) noexcept { return { mat._00, mat._10, mat._20, mat._01, mat._11, mat._21, mat._02, mat._12, mat._22 }; }
	template<typename T> STAR_FUNCTION constexpr mat<T, 4> transpose(const mat<T, 4>& mat) noexcept { return { mat._00, mat._10, mat._20, mat._30, mat._01, mat._11, mat._21, mat._31, mat._02, mat._12, mat._22, mat._32, mat._03, mat._13, mat._23, mat._33 }; }

	template<typename T> STAR_FUNCTION constexpr T determinant(const mat<T, 2>& mat) noexcept {
		return mat._00 * mat._11 - mat._10 * mat._01;
	}

	template<typename T> STAR_FUNCTION constexpr T determinant(const mat<T, 3>& mat) noexcept {
		return +mat._00 * (mat._11 * mat._22 - mat._21 * mat._12)
			- mat._10 * (mat._01 * mat._22 - mat._21 * mat._02)
			+ mat._20 * (mat._01 * mat._12 - mat._11 * mat._02);
	}

	template<typename T> STAR_FUNCTION constexpr T determinant(const mat<T, 4>& mat) noexcept {
		auto a = mat._22 * mat._33 - mat._32 * mat._23;
		auto b = mat._21 * mat._33 - mat._31 * mat._23;
		auto c = mat._21 * mat._32 - mat._31 * mat._22;
		auto d = mat._20 * mat._33 - mat._30 * mat._23;
		auto e = mat._20 * mat._32 - mat._30 * mat._22;
		auto f = mat._20 * mat._31 - mat._30 * mat._21;

		return +mat._00 * (mat._11 * a - mat._12 * b + mat._13 * c)
			- mat._01 * (mat._10 * a - mat._12 * d + mat._13 * e)
			+ mat._02 * (mat._10 * b - mat._11 * d + mat._13 * f)
			- mat._03 * (mat._10 * c - mat._11 * e + mat._12 * f);
	}

	template<typename T> STAR_FUNCTION constexpr mat<T, 2> inverse(const mat<T, 2>& mat) noexcept {
		auto determinantReciprocal = T(1) / (mat._00 * mat._11 - mat._10 * mat._01);

		return {
				+mat._11 * determinantReciprocal,
				-mat._01 * determinantReciprocal,
				-mat._10 * determinantReciprocal,
				+mat._00 * determinantReciprocal
		};
	}

	template<typename T> STAR_FUNCTION constexpr mat<T, 3> inverse(const mat<T, 3>& mat) noexcept {
		auto determinantReciprocal = T(1) / (+mat._00 * (mat._11 * mat._22 - mat._21 * mat._12)
			- mat._10 * (mat._01 * mat._22 - mat._21 * mat._02)
			+ mat._20 * (mat._01 * mat._12 - mat._11 * mat._02));

		return {
				(mat._11 * mat._22 - mat._12 * mat._21) * determinantReciprocal,
				(mat._21 * mat._02 - mat._22 * mat._01) * determinantReciprocal,
				(mat._01 * mat._12 - mat._02 * mat._11) * determinantReciprocal,
				(mat._12 * mat._20 - mat._10 * mat._22) * determinantReciprocal,
				(mat._22 * mat._00 - mat._20 * mat._02) * determinantReciprocal,
				(mat._02 * mat._10 - mat._00 * mat._12) * determinantReciprocal,
				(mat._10 * mat._21 - mat._11 * mat._20) * determinantReciprocal,
				(mat._20 * mat._01 - mat._21 * mat._00) * determinantReciprocal,
				(mat._00 * mat._11 - mat._01 * mat._10) * determinantReciprocal
		};
	}

	template<typename T> STAR_FUNCTION constexpr mat<T, 4> inverse(const mat<T, 4>& mat) noexcept {
		auto a = mat._22 * mat._33 - mat._32 * mat._23;
		auto b = mat._21 * mat._33 - mat._31 * mat._23;
		auto c = mat._21 * mat._32 - mat._31 * mat._22;
		auto d = mat._20 * mat._33 - mat._30 * mat._23;
		auto e = mat._20 * mat._32 - mat._30 * mat._22;
		auto f = mat._20 * mat._31 - mat._30 * mat._21;
		auto g = mat._02 * mat._33 - mat._32 * mat._03;
		auto h = mat._01 * mat._33 - mat._31 * mat._03;
		auto i = mat._01 * mat._32 - mat._31 * mat._02;
		auto j = mat._00 * mat._33 - mat._30 * mat._03;
		auto k = mat._00 * mat._32 - mat._30 * mat._02;
		auto l = mat._02 * mat._13 - mat._12 * mat._03;
		auto m = mat._01 * mat._13 - mat._11 * mat._03;
		auto n = mat._01 * mat._12 - mat._11 * mat._02;
		auto o = mat._00 * mat._13 - mat._10 * mat._03;
		auto p = mat._00 * mat._12 - mat._10 * mat._02;
		auto q = mat._00 * mat._11 - mat._10 * mat._01;
		auto r = mat._22 * mat._13 - mat._12 * mat._23;
		auto s = mat._21 * mat._13 - mat._11 * mat._23;
		auto t = mat._21 * mat._12 - mat._11 * mat._22;
		auto u = mat._20 * mat._13 - mat._10 * mat._23;
		auto v = mat._20 * mat._11 - mat._10 * mat._21;
		auto w = mat._10 * mat._22 - mat._20 * mat._12;
		auto x = mat._00 * mat._31 - mat._01 * mat._30;

		auto determinantReciprocal = T(1) / (+mat._00 * (mat._11 * a - mat._12 * b + mat._13 * c)
			- mat._01 * (mat._10 * a - mat._12 * d + mat._13 * e)
			+ mat._02 * (mat._10 * b - mat._11 * d + mat._13 * f)
			- mat._03 * (mat._10 * c - mat._11 * e + mat._12 * f));

		return {
			(+mat._11 * a - mat._12 * b + mat._13 * c) * determinantReciprocal,
			(+mat._21 * g - mat._22 * h + mat._23 * i) * determinantReciprocal,
			(+mat._31 * l - mat._32 * m + mat._33 * n) * determinantReciprocal,
			(+mat._01 * r - mat._02 * s + mat._03 * t) * determinantReciprocal,
			(+mat._12 * d - mat._13 * e - mat._10 * a) * determinantReciprocal,
			(+mat._22 * j - mat._23 * k - mat._20 * g) * determinantReciprocal,
			(+mat._32 * o - mat._33 * p - mat._30 * l) * determinantReciprocal,
			(+mat._02 * u + mat._03 * w - mat._00 * r) * determinantReciprocal,
			(+mat._13 * f + mat._10 * b - mat._11 * d) * determinantReciprocal,
			(+mat._23 * x + mat._20 * h - mat._21 * j) * determinantReciprocal,
			(+mat._33 * q + mat._30 * m - mat._31 * o) * determinantReciprocal,
			(+mat._03 * v + mat._00 * s - mat._01 * u) * determinantReciprocal,
			(-mat._10 * c + mat._11 * e - mat._12 * f) * determinantReciprocal,
			(-mat._20 * i + mat._21 * k - mat._22 * x) * determinantReciprocal,
			(-mat._30 * n + mat._31 * p - mat._32 * q) * determinantReciprocal,
			(-mat._00 * t - mat._01 * w - mat._02 * v) * determinantReciprocal
		};
	}

}

template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator*(star::mat<T, 2> lhs, star::vec<T, 2> rhs) noexcept {
	return {
			lhs._00 * rhs.x + lhs._10 * rhs.y,
			lhs._01 * rhs.x + lhs._11 * rhs.y
	};
}

template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator*(star::vec<T, 2> lhs, star::mat<T, 2> rhs) noexcept {
	return {
			rhs._00 * lhs.x + rhs._01 * lhs.y,
			rhs._10 * lhs.x + rhs._11 * lhs.y
	};
}

template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator*(const star::mat<T, 3>& lhs, star::vec<T, 3> rhs) noexcept {
	return {
			lhs._00 * rhs.x + lhs._10 * rhs.y + lhs._20 * rhs.z,
			lhs._01 * rhs.x + lhs._11 * rhs.y + lhs._21 * rhs.z,
			lhs._02 * rhs.x + lhs._12 * rhs.y + lhs._22 * rhs.z
	};
}

template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator*(star::vec<T, 3> lhs, const star::mat<T, 3>& rhs) noexcept {
	return {
			rhs._00 * lhs.x + rhs._01 * lhs.y + rhs._02 * lhs.z,
			rhs._10 * lhs.x + rhs._11 * lhs.y + rhs._12 * lhs.z,
			rhs._20 * lhs.x + rhs._21 * lhs.y + rhs._22 * lhs.z
	};
}

template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator*(const star::mat<T, 4>& lhs, star::vec<T, 4> rhs) noexcept {
	return {
			lhs._00 * rhs.x + lhs._10 * rhs.y + lhs._20 * rhs.z + lhs._30 * rhs.w,
			lhs._01 * rhs.x + lhs._11 * rhs.y + lhs._21 * rhs.z + lhs._31 * rhs.w,
			lhs._02 * rhs.x + lhs._12 * rhs.y + lhs._22 * rhs.z + lhs._32 * rhs.w,
			lhs._03 * rhs.x + lhs._13 * rhs.y + lhs._23 * rhs.z + lhs._33 * rhs.w
	};
}

template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator*(star::vec<T, 4> lhs, const star::mat<T, 4>& rhs) noexcept {
	return {
			rhs._00 * lhs.x + rhs._01 * lhs.y + rhs._02 * lhs.z + rhs._03 * lhs.w,
			rhs._10 * lhs.x + rhs._11 * lhs.y + rhs._12 * lhs.z + rhs._13 * lhs.w,
			rhs._20 * lhs.x + rhs._21 * lhs.y + rhs._22 * lhs.z + rhs._23 * lhs.w,
			rhs._30 * lhs.x + rhs._31 * lhs.y + rhs._32 * lhs.z + rhs._33 * lhs.w
	};
}

template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator*(star::mat<T, 2> lhs, star::mat<T, 2> rhs) noexcept {
	return {
			lhs._00 * rhs._00 + lhs._10 * rhs._01,
			lhs._01 * rhs._00 + lhs._11 * rhs._01,
			lhs._00 * rhs._10 + lhs._10 * rhs._11,
			lhs._01 * rhs._10 + lhs._11 * rhs._11
	};
}

template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator*(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept {
	return {
			lhs._00 * rhs._00 + lhs._10 * rhs._01 + lhs._20 * rhs._02,
			lhs._01 * rhs._00 + lhs._11 * rhs._01 + lhs._21 * rhs._02,
			lhs._02 * rhs._00 + lhs._12 * rhs._01 + lhs._22 * rhs._02,
			lhs._00 * rhs._10 + lhs._10 * rhs._11 + lhs._20 * rhs._12,
			lhs._01 * rhs._10 + lhs._11 * rhs._11 + lhs._21 * rhs._12,
			lhs._02 * rhs._10 + lhs._12 * rhs._11 + lhs._22 * rhs._12,
			lhs._00 * rhs._20 + lhs._10 * rhs._21 + lhs._20 * rhs._22,
			lhs._01 * rhs._20 + lhs._11 * rhs._21 + lhs._21 * rhs._22,
			lhs._02 * rhs._20 + lhs._12 * rhs._21 + lhs._22 * rhs._22
	};
}

template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator*(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept {
	return {
			lhs._00 * rhs._00 + lhs._10 * rhs._01 + lhs._20 * rhs._02 + lhs._30 * rhs._03,
			lhs._01 * rhs._00 + lhs._11 * rhs._01 + lhs._21 * rhs._02 + lhs._31 * rhs._03,
			lhs._02 * rhs._00 + lhs._12 * rhs._01 + lhs._22 * rhs._02 + lhs._32 * rhs._03,
			lhs._03 * rhs._00 + lhs._13 * rhs._01 + lhs._23 * rhs._02 + lhs._33 * rhs._03,
			lhs._00 * rhs._10 + lhs._10 * rhs._11 + lhs._20 * rhs._12 + lhs._30 * rhs._13,
			lhs._01 * rhs._10 + lhs._11 * rhs._11 + lhs._21 * rhs._12 + lhs._31 * rhs._13,
			lhs._02 * rhs._10 + lhs._12 * rhs._11 + lhs._22 * rhs._12 + lhs._32 * rhs._13,
			lhs._03 * rhs._10 + lhs._13 * rhs._11 + lhs._23 * rhs._12 + lhs._33 * rhs._13,
			lhs._00 * rhs._20 + lhs._10 * rhs._21 + lhs._20 * rhs._22 + lhs._30 * rhs._23,
			lhs._01 * rhs._20 + lhs._11 * rhs._21 + lhs._21 * rhs._22 + lhs._31 * rhs._23,
			lhs._02 * rhs._20 + lhs._12 * rhs._21 + lhs._22 * rhs._22 + lhs._32 * rhs._23,
			lhs._03 * rhs._20 + lhs._13 * rhs._21 + lhs._23 * rhs._22 + lhs._33 * rhs._23,
			lhs._00 * rhs._30 + lhs._10 * rhs._31 + lhs._20 * rhs._32 + lhs._30 * rhs._33,
			lhs._01 * rhs._30 + lhs._11 * rhs._31 + lhs._21 * rhs._32 + lhs._31 * rhs._33,
			lhs._02 * rhs._30 + lhs._12 * rhs._31 + lhs._22 * rhs._32 + lhs._32 * rhs._33,
			lhs._03 * rhs._30 + lhs._13 * rhs._31 + lhs._23 * rhs._32 + lhs._33 * rhs._33
	};
}

template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator+(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(+vec.x, +vec.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator+(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(+vec.x, +vec.y, +vec.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator+(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(+vec.x, +vec.y, +vec.z, +vec.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator+(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(+mat._00, +mat._01, +mat._10, +mat._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator+(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(+mat._00, +mat._01, +mat._02, +mat._10, +mat._11, +mat._12, +mat._20, +mat._21, +mat._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator+(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(+mat._00, +mat._01, +mat._02, +mat._03, +mat._10, +mat._11, +mat._12, +mat._13, +mat._20, +mat._21, +mat._22, +mat._23, +mat._30, +mat._31, +mat._32, +mat._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator-(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(-vec.x, -vec.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator-(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(-vec.x, -vec.y, -vec.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator-(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(-vec.x, -vec.y, -vec.z, -vec.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator-(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(-mat._00, -mat._01, -mat._10, -mat._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator-(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(-mat._00, -mat._01, -mat._02, -mat._10, -mat._11, -mat._12, -mat._20, -mat._21, -mat._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator-(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(-mat._00, -mat._01, -mat._02, -mat._03, -mat._10, -mat._11, -mat._12, -mat._13, -mat._20, -mat._21, -mat._22, -mat._23, -mat._30, -mat._31, -mat._32, -mat._33); }

template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator+(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x + rhs.x, lhs.y + rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator+(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator+(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z, lhs.w + rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator+(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x + rhs, lhs.y + rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator+(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x + rhs, lhs.y + rhs, lhs.z + rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator+(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x + rhs, lhs.y + rhs, lhs.z + rhs, lhs.w + rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator+(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs + rhs.x, lhs + rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator+(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs + rhs.x, lhs + rhs.y, lhs + rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator+(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs + rhs.x, lhs + rhs.y, lhs + rhs.z, lhs + rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator-(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x - rhs.x, lhs.y - rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator-(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator-(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z, lhs.w - rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator-(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x - rhs, lhs.y - rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator-(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x - rhs, lhs.y - rhs, lhs.z - rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator-(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x - rhs, lhs.y - rhs, lhs.z - rhs, lhs.w - rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator-(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs - rhs.x, lhs - rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator-(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs - rhs.x, lhs - rhs.y, lhs - rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator-(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs - rhs.x, lhs - rhs.y, lhs - rhs.z, lhs - rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator*(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x * rhs.x, lhs.y * rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator*(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator*(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z, lhs.w * rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator*(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x * rhs, lhs.y * rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator*(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator*(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs, lhs.w * rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator*(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs * rhs.x, lhs * rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator*(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs * rhs.x, lhs * rhs.y, lhs * rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator*(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs * rhs.x, lhs * rhs.y, lhs * rhs.z, lhs * rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator/(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x / rhs.x, lhs.y / rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator/(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x / rhs.x, lhs.y / rhs.y, lhs.z / rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator/(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x / rhs.x, lhs.y / rhs.y, lhs.z / rhs.z, lhs.w / rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator/(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x / rhs, lhs.y / rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator/(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator/(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs, lhs.w / rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator/(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs / rhs.x, lhs / rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator/(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs / rhs.x, lhs / rhs.y, lhs / rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator/(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs / rhs.x, lhs / rhs.y, lhs / rhs.z, lhs / rhs.w); }

template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator+=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x += rhs.x; lhs.y += rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator+=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x += rhs.x; lhs.y += rhs.y; lhs.z += rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator+=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x += rhs.x; lhs.y += rhs.y; lhs.z += rhs.z; lhs.w += rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator+=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x += rhs; lhs.y += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator+=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x += rhs; lhs.y += rhs; lhs.z += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator+=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x += rhs; lhs.y += rhs; lhs.z += rhs; lhs.w += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator-=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x -= rhs.x; lhs.y -= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator-=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x -= rhs.x; lhs.y -= rhs.y; lhs.z -= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator-=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x -= rhs.x; lhs.y -= rhs.y; lhs.z -= rhs.z; lhs.w -= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator-=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x -= rhs; lhs.y -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator-=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x -= rhs; lhs.y -= rhs; lhs.z -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator-=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x -= rhs; lhs.y -= rhs; lhs.z -= rhs; lhs.w -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator*=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x *= rhs.x; lhs.y *= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator*=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x *= rhs.x; lhs.y *= rhs.y; lhs.z *= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator*=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x *= rhs.x; lhs.y *= rhs.y; lhs.z *= rhs.z; lhs.w *= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator*=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x *= rhs; lhs.y *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator*=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x *= rhs; lhs.y *= rhs; lhs.z *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator*=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x *= rhs; lhs.y *= rhs; lhs.z *= rhs; lhs.w *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator/=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x /= rhs.x; lhs.y /= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator/=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x /= rhs.x; lhs.y /= rhs.y; lhs.z /= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator/=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x /= rhs.x; lhs.y /= rhs.y; lhs.z /= rhs.z; lhs.w /= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator/=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x /= rhs; lhs.y /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator/=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x /= rhs; lhs.y /= rhs; lhs.z /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator/=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x /= rhs; lhs.y /= rhs; lhs.z /= rhs; lhs.w /= rhs; return lhs; }

template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator*(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 * rhs, lhs._01 * rhs, lhs._10 * rhs, lhs._11 * rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator*(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 * rhs, lhs._01 * rhs, lhs._02 * rhs, lhs._10 * rhs, lhs._11 * rhs, lhs._12 * rhs, lhs._20 * rhs, lhs._21 * rhs, lhs._22 * rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator*(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 * rhs, lhs._01 * rhs, lhs._02 * rhs, lhs._03 * rhs, lhs._10 * rhs, lhs._11 * rhs, lhs._12 * rhs, lhs._13 * rhs, lhs._20 * rhs, lhs._21 * rhs, lhs._22 * rhs, lhs._23 * rhs, lhs._30 * rhs, lhs._31 * rhs, lhs._32 * rhs, lhs._33 * rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator/(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 / rhs, lhs._01 / rhs, lhs._10 / rhs, lhs._11 / rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator/(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 / rhs, lhs._01 / rhs, lhs._02 / rhs, lhs._10 / rhs, lhs._11 / rhs, lhs._12 / rhs, lhs._20 / rhs, lhs._21 / rhs, lhs._22 / rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator/(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 / rhs, lhs._01 / rhs, lhs._02 / rhs, lhs._03 / rhs, lhs._10 / rhs, lhs._11 / rhs, lhs._12 / rhs, lhs._13 / rhs, lhs._20 / rhs, lhs._21 / rhs, lhs._22 / rhs, lhs._23 / rhs, lhs._30 / rhs, lhs._31 / rhs, lhs._32 / rhs, lhs._33 / rhs); }

template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator*=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 *= rhs; lhs._01 *= rhs; lhs._10 *= rhs; lhs._11 *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator*=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 *= rhs; lhs._01 *= rhs; lhs._02 *= rhs; lhs._10 *= rhs; lhs._11 *= rhs; lhs._12 *= rhs; lhs._20 *= rhs; lhs._21 *= rhs; lhs._22 *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator*=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 *= rhs; lhs._01 *= rhs; lhs._02 *= rhs; lhs._03 *= rhs; lhs._10 *= rhs; lhs._11 *= rhs; lhs._12 *= rhs; lhs._13 *= rhs; lhs._20 *= rhs; lhs._21 *= rhs; lhs._22 *= rhs; lhs._23 *= rhs; lhs._30 *= rhs; lhs._31 *= rhs; lhs._32 *= rhs; lhs._33 *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator/=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 /= rhs; lhs._01 /= rhs; lhs._10 /= rhs; lhs._11 /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator/=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 /= rhs; lhs._01 /= rhs; lhs._02 /= rhs; lhs._10 /= rhs; lhs._11 /= rhs; lhs._12 /= rhs; lhs._20 /= rhs; lhs._21 /= rhs; lhs._22 /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator/=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 /= rhs; lhs._01 /= rhs; lhs._02 /= rhs; lhs._03 /= rhs; lhs._10 /= rhs; lhs._11 /= rhs; lhs._12 /= rhs; lhs._13 /= rhs; lhs._20 /= rhs; lhs._21 /= rhs; lhs._22 /= rhs; lhs._23 /= rhs; lhs._30 /= rhs; lhs._31 /= rhs; lhs._32 /= rhs; lhs._33 /= rhs; return lhs; }

template<typename T> STAR_FUNCTION constexpr bool operator==(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return lhs.x == rhs.x && lhs.y == rhs.y; }
template<typename T> STAR_FUNCTION constexpr bool operator==(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z; }
template<typename T> STAR_FUNCTION constexpr bool operator==(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z && lhs.w == rhs.w; }
template<typename T> STAR_FUNCTION constexpr bool operator==(const star::mat<T, 2>& lhs, const star::mat<T, 2>& rhs) noexcept { return lhs._00 == rhs._00 && lhs._01 == rhs._01 && lhs._10 == rhs._10 && lhs._11 == rhs._11; }
template<typename T> STAR_FUNCTION constexpr bool operator==(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept { return lhs._00 == rhs._00 && lhs._01 == rhs._01 && lhs._02 == rhs._02 && lhs._10 == rhs._10 && lhs._11 == rhs._11 && lhs._12 == rhs._12 && lhs._20 == rhs._20 && lhs._21 == rhs._21 && lhs._22 == rhs._22; }
template<typename T> STAR_FUNCTION constexpr bool operator==(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept { return lhs._00 == rhs._00 && lhs._01 == rhs._01 && lhs._02 == rhs._02 && lhs._03 == rhs._03 && lhs._10 == rhs._10 && lhs._11 == rhs._11 && lhs._12 == rhs._12 && lhs._13 == rhs._13 && lhs._20 == rhs._20 && lhs._21 == rhs._21 && lhs._22 == rhs._22 && lhs._23 == rhs._23 && lhs._30 == rhs._30 && lhs._31 == rhs._31 && lhs._32 == rhs._32 && lhs._33 == rhs._33; }

template<typename T> STAR_FUNCTION constexpr bool operator!=(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return lhs.x != rhs.x || lhs.y != rhs.y; }
template<typename T> STAR_FUNCTION constexpr bool operator!=(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return lhs.x != rhs.x || lhs.y != rhs.y || lhs.z != rhs.z; }
template<typename T> STAR_FUNCTION constexpr bool operator!=(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return lhs.x != rhs.x || lhs.y != rhs.y || lhs.z != rhs.z || lhs.w != rhs.w; }
template<typename T> STAR_FUNCTION constexpr bool operator!=(const star::mat<T, 2>& lhs, const star::mat<T, 2>& rhs) noexcept { return lhs._00 != rhs._00 || lhs._01 != rhs._01 || lhs._10 != rhs._10 || lhs._11 != rhs._11; }
template<typename T> STAR_FUNCTION constexpr bool operator!=(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept { return lhs._00 != rhs._00 || lhs._01 != rhs._01 || lhs._02 != rhs._02 || lhs._10 != rhs._10 || lhs._11 != rhs._11 || lhs._12 != rhs._12 || lhs._20 != rhs._20 || lhs._21 != rhs._21 || lhs._22 != rhs._22; }
template<typename T> STAR_FUNCTION constexpr bool operator!=(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept { return lhs._00 != rhs._00 || lhs._01 != rhs._01 || lhs._02 != rhs._02 || lhs._03 != rhs._03 || lhs._10 != rhs._10 || lhs._11 != rhs._11 || lhs._12 != rhs._12 || lhs._13 != rhs._13 || lhs._20 != rhs._20 || lhs._21 != rhs._21 || lhs._22 != rhs._22 || lhs._23 != rhs._23 || lhs._30 != rhs._30 || lhs._31 != rhs._31 || lhs._32 != rhs._32 || lhs._33 != rhs._33; }

