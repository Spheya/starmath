#pragma once

// Use compiler intrinsics to make some functions faster
//#define STAR_USE_INTRINSICS

// Force inline all the functions in the library
//#define STAR_FORCE_INLINE

#ifdef STAR_USE_INTRINSICS
#include <immintrin.h>
#endif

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
		STAR_FUNCTION constexpr vec(vec_base<T, S> base) noexcept : vec_base<T, S>(base) {}

	public:
		STAR_FUNCTION constexpr size_type size() const noexcept { return S; }
		STAR_FUNCTION constexpr value_type* data() noexcept { return &this->x; }
		STAR_FUNCTION constexpr const value_type* data() const noexcept { return &this->x; }

		STAR_FUNCTION constexpr value_type& operator[](size_type idx) { return data()[idx]; }
		STAR_FUNCTION constexpr const value_type& operator[](size_type idx) const { return data()[idx]; }

		STAR_FUNCTION constexpr iterator begin() noexcept { return data(); };
		STAR_FUNCTION constexpr const_iterator begin() const noexcept { return data(); }
		STAR_FUNCTION constexpr iterator end() noexcept { return data() + size(); };
		STAR_FUNCTION constexpr const_iterator end() const noexcept { return data() + size(); }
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
		STAR_FUNCTION constexpr size_type size() const noexcept { return S * S; }
		STAR_FUNCTION constexpr value_type* data() noexcept { return &this->_00; }
		STAR_FUNCTION constexpr const value_type* data() const noexcept { return &this->_00; }

		STAR_FUNCTION constexpr col_type& operator[](size_type idx) { return ((col_type*)&this->_00)[idx]; }
		STAR_FUNCTION constexpr const col_type& operator[](size_type idx) const { return ((col_type*)&this->_00)[idx]; }

		STAR_FUNCTION constexpr iterator begin() noexcept { return data(); };
		STAR_FUNCTION constexpr const_iterator begin() const noexcept { return data(); }
		STAR_FUNCTION constexpr iterator end() noexcept { return data() + size(); };
		STAR_FUNCTION constexpr const_iterator end() const noexcept { return data() + size(); }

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
	using imat2 = mat<int, 2>;
	using imat3 = mat<int, 3>;
	using imat4 = mat<int, 4>;
	using umat2 = mat<unsigned, 2>;
	using umat3 = mat<unsigned, 3>;
	using umat4 = mat<unsigned, 4>;
	using bmat2 = mat<bool, 2>;
	using bmat3 = mat<bool, 3>;
	using bmat4 = mat<bool, 4>;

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

	template<typename T> STAR_FUNCTION T fastSqrt(T value) noexcept { return star::sqrt(value); }
	template<typename T> STAR_FUNCTION T fastRsqrt(T value) noexcept { return star::rsqrt(value); }
	template<typename T> STAR_FUNCTION T fastPow(T a, T b) noexcept { return star::pow(a, b); }
	template<typename T> STAR_FUNCTION T fastExp(T value) noexcept { return star::exp(value); }
	template<typename T> STAR_FUNCTION T fastLn(T value) noexcept { return star::ln(value); }
	template<typename T> STAR_FUNCTION T fastSin(T value) noexcept { return star::sin(value); }
	template<typename T> STAR_FUNCTION T fastCos(T value) noexcept { return star::cos(value); }
	template<typename T> STAR_FUNCTION T fastTan(T value) noexcept { return star::tan(value); }

#if defined(__CUDACC__) && defined(STAR_USE_INTRINSICS)
	template<> STAR_FUNCTION float rsqrt<float>(float value) noexcept { return ::rsqrtf(value); }
	template<> STAR_FUNCTION double rsqrt<double>(double value) noexcept { return ::rsqrt(value); }

	template<> STAR_FUNCTION float fastPow<float>(float a, float b) noexcept {
#ifdef __CUDA_ARCH__ 
		return __powf(a, b);
#else
		return star::pow(a, b);
#endif
	}

	template<> STAR_FUNCTION float fastExp<float>(float value) noexcept {
#ifdef __CUDA_ARCH__ 
		return __expf(value);
#else
		return star::exp(value);
#endif
	}

	template<> STAR_FUNCTION float fastLn<float>(float value) noexcept {
#ifdef __CUDA_ARCH__ 
		return __logf(value);
#else
		return star::ln(value);
#endif
	}

	template<> STAR_FUNCTION float fastSin<float>(float value) noexcept {
#ifdef __CUDA_ARCH__ 
		return __sinf(value);
#else
		return star::ln(value);
#endif
	}

	template<> STAR_FUNCTION float fastCos<float>(float value) noexcept {
#ifdef __CUDA_ARCH__ 
		return __cosf(value);
#else
		return star::ln(value);
#endif
	}

	template<> STAR_FUNCTION float fastTan<float>(float value) noexcept {
#ifdef __CUDA_ARCH__ 
		return __tanf(value);
#else
		return star::ln(value);
#endif
	}
#endif

#ifdef STAR_USE_INTRINSICS
	template<> STAR_FUNCTION float fastSqrt<float>(float value) noexcept {
#ifdef _WIN32 
		__m128 f4;
		*((float*)&f4) = value;
		__m128 result = _mm_sqrt_ss(f4);
		return *((float*)&result);
#else
		return star::sqrt(value);
#endif
	}
	template<> STAR_FUNCTION float fastRsqrt<float>(float value) noexcept {
#ifdef _WIN32 
		__m128 f4;
		*((float*)&f4) = value;
		__m128 result = _mm_rsqrt_ss(f4);
		return *((float*)&result);
#else
		return star::rsqrt(value);
#endif
	}
#endif

	STAR_FUNCTION bool badFloat(float a) noexcept { return (*(unsigned*)(&a) & 0x7fffffff) >= 0x7f800000; }

	template<typename T> STAR_FUNCTION constexpr T lerp(T a, T b, T t) noexcept { return t * b + (T(1) - t) * a; }
	template<typename T, unsigned S> STAR_FUNCTION constexpr vec<T, S> lerp(vec<T, S> a, vec<T, S> b, T t) noexcept { return t * b + (T(1) - t) * a; }
	template<typename T, unsigned S> STAR_FUNCTION constexpr mat<T, S> lerp(mat<T, S> a, mat<T, S> b, T t) noexcept { return t * b + (T(1) - t) * a; }

	template<typename T> STAR_FUNCTION constexpr T min(T a, T b, T c) noexcept { return star::min(star::min(a, b), c); }
	template<typename T> STAR_FUNCTION constexpr T max(T a, T b, T c) noexcept { return star::max(star::max(a, b), c); }

	template<typename T, typename F> STAR_FUNCTION constexpr auto map(vec<T, 2> v, F&& f) -> vec<decltype(f(v.x)), 2> { return { f(v.x), f(v.y) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(vec<T, 3> v, F&& f) -> vec<decltype(f(v.x)), 3> { return { f(v.x), f(v.y), f(v.z) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(vec<T, 4> v, F&& f) -> vec<decltype(f(v.x)), 4> { return { f(v.x), f(v.y), f(v.z), f(v.w) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(vec<T, 2> a, vec<T, 2> b, F&& f) -> vec<decltype(f(a.x, b.x)), 2> { return { f(a.x, b.x), f(a.y, b.y) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(vec<T, 3> a, vec<T, 3> b, F&& f) -> vec<decltype(f(a.x, b.x)), 3> { return { f(a.x, b.x), f(a.y, b.y), f(a.z, b.z) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(vec<T, 4> a, vec<T, 4> b, F&& f) -> vec<decltype(f(a.x, b.x)), 4> { return { f(a.x, b.x), f(a.y, b.y), f(a.z, b.z), f(a.w, b.w) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(const mat<T, 2>& m, F&& f) -> mat<decltype(f(m._00)), 2> { return { f(m._00), f(m._01), f(m._10), f(m._11) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(const mat<T, 3>& m, F&& f) -> mat<decltype(f(m._00)), 3> { return { f(m._00), f(m._01), f(m._02), f(m._10), f(m._11), f(m._12), f(m._20), f(m._21), f(m._22) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(const mat<T, 4>& m, F&& f) -> mat<decltype(f(m._00)), 4> { return { f(m._00), f(m._01), f(m._02), f(m._03), f(m._10), f(m._11), f(m._12), f(m._13), f(m._20), f(m._21), f(m._22), f(m._23), f(m._30), f(m._31), f(m._32), f(m._33) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(const mat<T, 2>& a, const mat<T, 2>& b, F&& f) -> mat<decltype(f(a._00)), 2> { return { f(a._00, b._00), f(a._01, b._01), f(a._10, b._10), f(a._11, b._11) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(const mat<T, 3>& a, const mat<T, 3>& b, F&& f) -> mat<decltype(f(a._00)), 3> { return { f(a._00, b._00), f(a._01, b._01), f(a._02, b._02), f(a._10, b._10), f(a._11, b._11), f(a._12, b._12), f(a._20, b._20), f(a._21, b._21), f(a._22, b._22) }; }
	template<typename T, typename F> STAR_FUNCTION constexpr auto map(const mat<T, 4>& a, const mat<T, 4>& b, F&& f) -> mat<decltype(f(a._00)), 4> { return { f(a._00, b._00), f(a._01, b._01), f(a._02, b._02), f(a._03, b._03), f(a._10, b._10), f(a._11, b._11), f(a._12, b._12), f(a._13, b._13), f(a._20, b._20), f(a._21, b._21), f(a._22, b._22), f(a._23, b._23), f(a._30, b._30), f(a._31, b._31), f(a._32, b._32), f(a._33, b._33) }; }

	template<typename T> STAR_FUNCTION constexpr T cosTheta(vec<T, 3> vec) noexcept { return vec.z; }
	template<typename T> STAR_FUNCTION constexpr T cos2Theta(vec<T, 3> vec) noexcept { return vec.z * vec.z; }
	template<typename T> STAR_FUNCTION constexpr T sinTheta(vec<T, 3> vec) noexcept { return star::sqrt(T(1) - vec.z * vec.z); }
	template<typename T> STAR_FUNCTION constexpr T sin2Theta(vec<T, 3> vec) noexcept { return T(1) - vec.z * vec.z; }
	template<typename T> STAR_FUNCTION constexpr T tanTheta(vec<T, 3> vec) noexcept { return star::sqrt(T(1) - vec.z * vec.z) / vec.z; }
	template<typename T> STAR_FUNCTION constexpr T tan2Theta(vec<T, 3> vec) noexcept { return T(1) / (vec.z * vec.z) - T(1); }
	template<typename T> STAR_FUNCTION constexpr T cosPhi(vec<T, 3> vec) noexcept { const float s = sinTheta(vec); return (s == T(0)) ? T(1) : (vec.x / s); }
	template<typename T> STAR_FUNCTION constexpr T cos2Phi(vec<T, 3> vec) noexcept { return star::sqr(star::cosPhi(vec)); }
	template<typename T> STAR_FUNCTION constexpr T sinPhi(vec<T, 3> vec) noexcept { const float s = sinTheta(vec); return (s == T(0)) ? T(0) : (vec.y / s); }
	template<typename T> STAR_FUNCTION constexpr T sin2Phi(vec<T, 3> vec) noexcept { return star::sqr(star::sinPhi(vec)); }
	template<typename T> STAR_FUNCTION constexpr T tanPhi(vec<T, 3> vec) noexcept { return vec.y / vec.x; }
	template<typename T> STAR_FUNCTION constexpr T tan2Phi(vec<T, 3> vec) noexcept { return star::sqr(vec.y / vec.x); }

	template<typename T> STAR_FUNCTION constexpr T dot(vec<T, 2> a, vec<T, 2> b) noexcept { return a.x * b.x + a.y * b.y; }
	template<typename T> STAR_FUNCTION constexpr T dot(vec<T, 3> a, vec<T, 3> b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
	template<typename T> STAR_FUNCTION constexpr T dot(vec<T, 4> a, vec<T, 4> b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

	template<typename T> STAR_FUNCTION T length(vec<T, 2> vec) noexcept { return star::sqrt(vec.x * vec.x + vec.y * vec.y); }
	template<typename T> STAR_FUNCTION T length(vec<T, 3> vec) noexcept { return star::sqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z); }
	template<typename T> STAR_FUNCTION T length(vec<T, 4> vec) noexcept { return star::sqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w); }

	template<typename T> STAR_FUNCTION T fastLength(vec<T, 2> vec) noexcept { return star::fastSqrt(vec.x * vec.x + vec.y * vec.y); }
	template<typename T> STAR_FUNCTION T fastLength(vec<T, 3> vec) noexcept { return star::fastSqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z); }
	template<typename T> STAR_FUNCTION T fastLength(vec<T, 4> vec) noexcept { return star::fastSqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w); }

	template<typename T> STAR_FUNCTION T lengthSquared(vec<T, 2> vec) noexcept { return vec.x * vec.x + vec.y * vec.y; }
	template<typename T> STAR_FUNCTION T lengthSquared(vec<T, 3> vec) noexcept { return vec.x * vec.x + vec.y * vec.y + vec.z * vec.z; }
	template<typename T> STAR_FUNCTION T lengthSquared(vec<T, 4> vec) noexcept { return vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w; }

	template<typename T> STAR_FUNCTION T distance(vec<T, 2> a, vec<T, 2> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; return star::sqrt(dx * dx + dy * dy); }
	template<typename T> STAR_FUNCTION T distance(vec<T, 3> a, vec<T, 3> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; float dz = a.z - b.z; return star::sqrt(dx * dx + dy * dy + dz * dz); }
	template<typename T> STAR_FUNCTION T distance(vec<T, 4> a, vec<T, 4> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; float dz = a.z - b.z; float dw = a.w - b.w; return star::sqrt(dx * dx + dy * dy + dz * dz + dw * dw); }

	template<typename T> STAR_FUNCTION T fastDistance(vec<T, 2> a, vec<T, 2> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; return star::fastSqrt(dx * dx + dy * dy); }
	template<typename T> STAR_FUNCTION T fastDistance(vec<T, 3> a, vec<T, 3> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; float dz = a.z - b.z; return star::fastSqrt(dx * dx + dy * dy + dz * dz); }
	template<typename T> STAR_FUNCTION T fastDistance(vec<T, 4> a, vec<T, 4> b) noexcept { float dx = a.x - b.x; float dy = a.y - b.y; float dz = a.z - b.z; float dw = a.w - b.w; return star::fastSqrt(dx * dx + dy * dy + dz * dz + dw * dw); }

	template<typename T> STAR_FUNCTION vec<T, 2> normalize(vec<T, 2> vec) noexcept { return vec * star::rsqrt(vec.x * vec.x + vec.y * vec.y); }
	template<typename T> STAR_FUNCTION vec<T, 3> normalize(vec<T, 3> vec) noexcept { return vec * star::rsqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z); }
	template<typename T> STAR_FUNCTION vec<T, 4> normalize(vec<T, 4> vec) noexcept { return vec * star::rsqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w); }

	template<typename T> STAR_FUNCTION vec<T, 2> fastNormalize(vec<T, 2> vec) noexcept { return vec * star::fastRsqrt(vec.x * vec.x + vec.y * vec.y); }
	template<typename T> STAR_FUNCTION vec<T, 3> fastNormalize(vec<T, 3> vec) noexcept { return vec * star::fastRsqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z); }
	template<typename T> STAR_FUNCTION vec<T, 4> fastNormalize(vec<T, 4> vec) noexcept { return vec * star::fastRsqrt(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w); }

	template<typename T> STAR_FUNCTION constexpr vec<T, 3> cross(vec<T, 3> a, vec<T, 3> b) noexcept { return { a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - b.x * a.y }; }

	template<typename T> STAR_FUNCTION constexpr mat<T, 3> orthonormalBasis(vec<T, 3> n) noexcept {
		vec<T, 3> t = fastNormalize(cross(n, abs(n.y) > T(0.9999) ? vec3(T(1), T(0), T(0)) : vec3(T(0), T(1), T(0))));
		return { t, cross(t, n), n };
	}

	template<typename T> STAR_FUNCTION constexpr mat<T, 3> orthonormalBasis(vec<T, 3> n, vec<T, 3> t) noexcept {
		return { t, cross(n, t), n };
	}

	template<typename T> STAR_FUNCTION constexpr T fresnel(T cosTheta, T r0) {
		T tmp0 = T(1) - cosTheta;
		T tmp1 = tmp0 * tmp0;
		return r0 + (T(1) - r0) * (tmp1 * tmp1 * tmp0);
	}

	template<typename T, unsigned S> STAR_FUNCTION constexpr vec<T, S> reflect(vec<T, S> i, vec<T, S> n) {
		return i - (T(2) * dot(n, i)) * n;
	}

	template<typename T, unsigned S> STAR_FUNCTION constexpr vec<T, S> refract(vec<T, S> i, vec<T, S> n, T eta) {
		T nDotI = dot(n, i);
		T k = T(1) - eta * eta * (T(1) - nDotI * nDotI);
		if (k < T(0)) return vec<T, S>(T(0));
		return eta * i - (eta * nDotI + star::sqrt(k)) * n;
	}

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
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator~(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(~vec.x, ~vec.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator~(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(~vec.x, ~vec.y, ~vec.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator~(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(~vec.x, ~vec.y, ~vec.z, ~vec.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator~(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(~mat._00, ~mat._01, ~mat._10, ~mat._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator~(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(~mat._00, ~mat._01, ~mat._02, ~mat._10, ~mat._11, ~mat._12, ~mat._20, ~mat._21, ~mat._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator~(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(~mat._00, ~mat._01, ~mat._02, ~mat._03, ~mat._10, ~mat._11, ~mat._12, ~mat._13, ~mat._20, ~mat._21, ~mat._22, ~mat._23, ~mat._30, ~mat._31, ~mat._32, ~mat._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator!(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(!vec.x, !vec.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator!(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(!vec.x, !vec.y, !vec.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator!(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(!vec.x, !vec.y, !vec.z, !vec.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator!(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(!mat._00, !mat._01, !mat._10, !mat._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator!(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(!mat._00, !mat._01, !mat._02, !mat._10, !mat._11, !mat._12, !mat._20, !mat._21, !mat._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator!(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(!mat._00, !mat._01, !mat._02, !mat._03, !mat._10, !mat._11, !mat._12, !mat._13, !mat._20, !mat._21, !mat._22, !mat._23, !mat._30, !mat._31, !mat._32, !mat._33); }

template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator+(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x + rhs.x, lhs.y + rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator+(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator+(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z, lhs.w + rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator+(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x + rhs, lhs.y + rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator+(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x + rhs, lhs.y + rhs, lhs.z + rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator+(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x + rhs, lhs.y + rhs, lhs.z + rhs, lhs.w + rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator+(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs + rhs.x, lhs + rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator+(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs + rhs.x, lhs + rhs.y, lhs + rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator+(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs + rhs.x, lhs + rhs.y, lhs + rhs.z, lhs + rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator+(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 + rhs, lhs._01 + rhs, lhs._10 + rhs, lhs._11 + rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator+(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 + rhs, lhs._01 + rhs, lhs._02 + rhs, lhs._10 + rhs, lhs._11 + rhs, lhs._12 + rhs, lhs._20 + rhs, lhs._21 + rhs, lhs._22 + rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator+(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 + rhs, lhs._01 + rhs, lhs._02 + rhs, lhs._03 + rhs, lhs._10 + rhs, lhs._11 + rhs, lhs._12 + rhs, lhs._13 + rhs, lhs._20 + rhs, lhs._21 + rhs, lhs._22 + rhs, lhs._23 + rhs, lhs._30 + rhs, lhs._31 + rhs, lhs._32 + rhs, lhs._33 + rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator+(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs + rhs._00, lhs + rhs._01, lhs + rhs._10, lhs + rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator+(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs + rhs._00, lhs + rhs._01, lhs + rhs._02, lhs + rhs._10, lhs + rhs._11, lhs + rhs._12, lhs + rhs._20, lhs + rhs._21, lhs + rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator+(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs + rhs._00, lhs + rhs._01, lhs + rhs._02, lhs + rhs._03, lhs + rhs._10, lhs + rhs._11, lhs + rhs._12, lhs + rhs._13, lhs + rhs._20, lhs + rhs._21, lhs + rhs._22, lhs + rhs._23, lhs + rhs._30, lhs + rhs._31, lhs + rhs._32, lhs + rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator-(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x - rhs.x, lhs.y - rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator-(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator-(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z, lhs.w - rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator-(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x - rhs, lhs.y - rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator-(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x - rhs, lhs.y - rhs, lhs.z - rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator-(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x - rhs, lhs.y - rhs, lhs.z - rhs, lhs.w - rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator-(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs - rhs.x, lhs - rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator-(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs - rhs.x, lhs - rhs.y, lhs - rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator-(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs - rhs.x, lhs - rhs.y, lhs - rhs.z, lhs - rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator-(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 - rhs, lhs._01 - rhs, lhs._10 - rhs, lhs._11 - rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator-(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 - rhs, lhs._01 - rhs, lhs._02 - rhs, lhs._10 - rhs, lhs._11 - rhs, lhs._12 - rhs, lhs._20 - rhs, lhs._21 - rhs, lhs._22 - rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator-(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 - rhs, lhs._01 - rhs, lhs._02 - rhs, lhs._03 - rhs, lhs._10 - rhs, lhs._11 - rhs, lhs._12 - rhs, lhs._13 - rhs, lhs._20 - rhs, lhs._21 - rhs, lhs._22 - rhs, lhs._23 - rhs, lhs._30 - rhs, lhs._31 - rhs, lhs._32 - rhs, lhs._33 - rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator-(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs - rhs._00, lhs - rhs._01, lhs - rhs._10, lhs - rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator-(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs - rhs._00, lhs - rhs._01, lhs - rhs._02, lhs - rhs._10, lhs - rhs._11, lhs - rhs._12, lhs - rhs._20, lhs - rhs._21, lhs - rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator-(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs - rhs._00, lhs - rhs._01, lhs - rhs._02, lhs - rhs._03, lhs - rhs._10, lhs - rhs._11, lhs - rhs._12, lhs - rhs._13, lhs - rhs._20, lhs - rhs._21, lhs - rhs._22, lhs - rhs._23, lhs - rhs._30, lhs - rhs._31, lhs - rhs._32, lhs - rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator*(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x * rhs.x, lhs.y * rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator*(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator*(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z, lhs.w * rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator*(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x * rhs, lhs.y * rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator*(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator*(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs, lhs.w * rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator*(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs * rhs.x, lhs * rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator*(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs * rhs.x, lhs * rhs.y, lhs * rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator*(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs * rhs.x, lhs * rhs.y, lhs * rhs.z, lhs * rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator*(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 * rhs, lhs._01 * rhs, lhs._10 * rhs, lhs._11 * rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator*(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 * rhs, lhs._01 * rhs, lhs._02 * rhs, lhs._10 * rhs, lhs._11 * rhs, lhs._12 * rhs, lhs._20 * rhs, lhs._21 * rhs, lhs._22 * rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator*(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 * rhs, lhs._01 * rhs, lhs._02 * rhs, lhs._03 * rhs, lhs._10 * rhs, lhs._11 * rhs, lhs._12 * rhs, lhs._13 * rhs, lhs._20 * rhs, lhs._21 * rhs, lhs._22 * rhs, lhs._23 * rhs, lhs._30 * rhs, lhs._31 * rhs, lhs._32 * rhs, lhs._33 * rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator*(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs * rhs._00, lhs * rhs._01, lhs * rhs._10, lhs * rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator*(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs * rhs._00, lhs * rhs._01, lhs * rhs._02, lhs * rhs._10, lhs * rhs._11, lhs * rhs._12, lhs * rhs._20, lhs * rhs._21, lhs * rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator*(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs * rhs._00, lhs * rhs._01, lhs * rhs._02, lhs * rhs._03, lhs * rhs._10, lhs * rhs._11, lhs * rhs._12, lhs * rhs._13, lhs * rhs._20, lhs * rhs._21, lhs * rhs._22, lhs * rhs._23, lhs * rhs._30, lhs * rhs._31, lhs * rhs._32, lhs * rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator/(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x / rhs.x, lhs.y / rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator/(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x / rhs.x, lhs.y / rhs.y, lhs.z / rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator/(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x / rhs.x, lhs.y / rhs.y, lhs.z / rhs.z, lhs.w / rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator/(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x / rhs, lhs.y / rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator/(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator/(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs, lhs.w / rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator/(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs / rhs.x, lhs / rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator/(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs / rhs.x, lhs / rhs.y, lhs / rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator/(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs / rhs.x, lhs / rhs.y, lhs / rhs.z, lhs / rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator/(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 / rhs, lhs._01 / rhs, lhs._10 / rhs, lhs._11 / rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator/(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 / rhs, lhs._01 / rhs, lhs._02 / rhs, lhs._10 / rhs, lhs._11 / rhs, lhs._12 / rhs, lhs._20 / rhs, lhs._21 / rhs, lhs._22 / rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator/(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 / rhs, lhs._01 / rhs, lhs._02 / rhs, lhs._03 / rhs, lhs._10 / rhs, lhs._11 / rhs, lhs._12 / rhs, lhs._13 / rhs, lhs._20 / rhs, lhs._21 / rhs, lhs._22 / rhs, lhs._23 / rhs, lhs._30 / rhs, lhs._31 / rhs, lhs._32 / rhs, lhs._33 / rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator/(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs / rhs._00, lhs / rhs._01, lhs / rhs._10, lhs / rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator/(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs / rhs._00, lhs / rhs._01, lhs / rhs._02, lhs / rhs._10, lhs / rhs._11, lhs / rhs._12, lhs / rhs._20, lhs / rhs._21, lhs / rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator/(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs / rhs._00, lhs / rhs._01, lhs / rhs._02, lhs / rhs._03, lhs / rhs._10, lhs / rhs._11, lhs / rhs._12, lhs / rhs._13, lhs / rhs._20, lhs / rhs._21, lhs / rhs._22, lhs / rhs._23, lhs / rhs._30, lhs / rhs._31, lhs / rhs._32, lhs / rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator%(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x % rhs.x, lhs.y % rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator%(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x % rhs.x, lhs.y % rhs.y, lhs.z % rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator%(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x % rhs.x, lhs.y % rhs.y, lhs.z % rhs.z, lhs.w % rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator%(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x % rhs, lhs.y % rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator%(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x % rhs, lhs.y % rhs, lhs.z % rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator%(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x % rhs, lhs.y % rhs, lhs.z % rhs, lhs.w % rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator%(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs % rhs.x, lhs % rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator%(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs % rhs.x, lhs % rhs.y, lhs % rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator%(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs % rhs.x, lhs % rhs.y, lhs % rhs.z, lhs % rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator%(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 % rhs, lhs._01 % rhs, lhs._10 % rhs, lhs._11 % rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator%(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 % rhs, lhs._01 % rhs, lhs._02 % rhs, lhs._10 % rhs, lhs._11 % rhs, lhs._12 % rhs, lhs._20 % rhs, lhs._21 % rhs, lhs._22 % rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator%(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 % rhs, lhs._01 % rhs, lhs._02 % rhs, lhs._03 % rhs, lhs._10 % rhs, lhs._11 % rhs, lhs._12 % rhs, lhs._13 % rhs, lhs._20 % rhs, lhs._21 % rhs, lhs._22 % rhs, lhs._23 % rhs, lhs._30 % rhs, lhs._31 % rhs, lhs._32 % rhs, lhs._33 % rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator%(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs % rhs._00, lhs % rhs._01, lhs % rhs._10, lhs % rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator%(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs % rhs._00, lhs % rhs._01, lhs % rhs._02, lhs % rhs._10, lhs % rhs._11, lhs % rhs._12, lhs % rhs._20, lhs % rhs._21, lhs % rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator%(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs % rhs._00, lhs % rhs._01, lhs % rhs._02, lhs % rhs._03, lhs % rhs._10, lhs % rhs._11, lhs % rhs._12, lhs % rhs._13, lhs % rhs._20, lhs % rhs._21, lhs % rhs._22, lhs % rhs._23, lhs % rhs._30, lhs % rhs._31, lhs % rhs._32, lhs % rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator&(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x & rhs.x, lhs.y & rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator&(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x & rhs.x, lhs.y & rhs.y, lhs.z & rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator&(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x & rhs.x, lhs.y & rhs.y, lhs.z & rhs.z, lhs.w & rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator&(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x & rhs, lhs.y & rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator&(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x & rhs, lhs.y & rhs, lhs.z & rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator&(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x & rhs, lhs.y & rhs, lhs.z & rhs, lhs.w & rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator&(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs & rhs.x, lhs & rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator&(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs & rhs.x, lhs & rhs.y, lhs & rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator&(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs & rhs.x, lhs & rhs.y, lhs & rhs.z, lhs & rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator&(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 & rhs, lhs._01 & rhs, lhs._10 & rhs, lhs._11 & rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator&(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 & rhs, lhs._01 & rhs, lhs._02 & rhs, lhs._10 & rhs, lhs._11 & rhs, lhs._12 & rhs, lhs._20 & rhs, lhs._21 & rhs, lhs._22 & rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator&(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 & rhs, lhs._01 & rhs, lhs._02 & rhs, lhs._03 & rhs, lhs._10 & rhs, lhs._11 & rhs, lhs._12 & rhs, lhs._13 & rhs, lhs._20 & rhs, lhs._21 & rhs, lhs._22 & rhs, lhs._23 & rhs, lhs._30 & rhs, lhs._31 & rhs, lhs._32 & rhs, lhs._33 & rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator&(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs & rhs._00, lhs & rhs._01, lhs & rhs._10, lhs & rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator&(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs & rhs._00, lhs & rhs._01, lhs & rhs._02, lhs & rhs._10, lhs & rhs._11, lhs & rhs._12, lhs & rhs._20, lhs & rhs._21, lhs & rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator&(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs & rhs._00, lhs & rhs._01, lhs & rhs._02, lhs & rhs._03, lhs & rhs._10, lhs & rhs._11, lhs & rhs._12, lhs & rhs._13, lhs & rhs._20, lhs & rhs._21, lhs & rhs._22, lhs & rhs._23, lhs & rhs._30, lhs & rhs._31, lhs & rhs._32, lhs & rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator|(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x | rhs.x, lhs.y | rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator|(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x | rhs.x, lhs.y | rhs.y, lhs.z | rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator|(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x | rhs.x, lhs.y | rhs.y, lhs.z | rhs.z, lhs.w | rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator|(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x | rhs, lhs.y | rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator|(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x | rhs, lhs.y | rhs, lhs.z | rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator|(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x | rhs, lhs.y | rhs, lhs.z | rhs, lhs.w | rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator|(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs | rhs.x, lhs | rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator|(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs | rhs.x, lhs | rhs.y, lhs | rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator|(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs | rhs.x, lhs | rhs.y, lhs | rhs.z, lhs | rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator|(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 | rhs, lhs._01 | rhs, lhs._10 | rhs, lhs._11 | rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator|(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 | rhs, lhs._01 | rhs, lhs._02 | rhs, lhs._10 | rhs, lhs._11 | rhs, lhs._12 | rhs, lhs._20 | rhs, lhs._21 | rhs, lhs._22 | rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator|(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 | rhs, lhs._01 | rhs, lhs._02 | rhs, lhs._03 | rhs, lhs._10 | rhs, lhs._11 | rhs, lhs._12 | rhs, lhs._13 | rhs, lhs._20 | rhs, lhs._21 | rhs, lhs._22 | rhs, lhs._23 | rhs, lhs._30 | rhs, lhs._31 | rhs, lhs._32 | rhs, lhs._33 | rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator|(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs | rhs._00, lhs | rhs._01, lhs | rhs._10, lhs | rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator|(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs | rhs._00, lhs | rhs._01, lhs | rhs._02, lhs | rhs._10, lhs | rhs._11, lhs | rhs._12, lhs | rhs._20, lhs | rhs._21, lhs | rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator|(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs | rhs._00, lhs | rhs._01, lhs | rhs._02, lhs | rhs._03, lhs | rhs._10, lhs | rhs._11, lhs | rhs._12, lhs | rhs._13, lhs | rhs._20, lhs | rhs._21, lhs | rhs._22, lhs | rhs._23, lhs | rhs._30, lhs | rhs._31, lhs | rhs._32, lhs | rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator^(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x ^ rhs.x, lhs.y ^ rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator^(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x ^ rhs.x, lhs.y ^ rhs.y, lhs.z ^ rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator^(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x ^ rhs.x, lhs.y ^ rhs.y, lhs.z ^ rhs.z, lhs.w ^ rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator^(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x ^ rhs, lhs.y ^ rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator^(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x ^ rhs, lhs.y ^ rhs, lhs.z ^ rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator^(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x ^ rhs, lhs.y ^ rhs, lhs.z ^ rhs, lhs.w ^ rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator^(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs ^ rhs.x, lhs ^ rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator^(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs ^ rhs.x, lhs ^ rhs.y, lhs ^ rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator^(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs ^ rhs.x, lhs ^ rhs.y, lhs ^ rhs.z, lhs ^ rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator^(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 ^ rhs, lhs._01 ^ rhs, lhs._10 ^ rhs, lhs._11 ^ rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator^(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 ^ rhs, lhs._01 ^ rhs, lhs._02 ^ rhs, lhs._10 ^ rhs, lhs._11 ^ rhs, lhs._12 ^ rhs, lhs._20 ^ rhs, lhs._21 ^ rhs, lhs._22 ^ rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator^(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 ^ rhs, lhs._01 ^ rhs, lhs._02 ^ rhs, lhs._03 ^ rhs, lhs._10 ^ rhs, lhs._11 ^ rhs, lhs._12 ^ rhs, lhs._13 ^ rhs, lhs._20 ^ rhs, lhs._21 ^ rhs, lhs._22 ^ rhs, lhs._23 ^ rhs, lhs._30 ^ rhs, lhs._31 ^ rhs, lhs._32 ^ rhs, lhs._33 ^ rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator^(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs ^ rhs._00, lhs ^ rhs._01, lhs ^ rhs._10, lhs ^ rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator^(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs ^ rhs._00, lhs ^ rhs._01, lhs ^ rhs._02, lhs ^ rhs._10, lhs ^ rhs._11, lhs ^ rhs._12, lhs ^ rhs._20, lhs ^ rhs._21, lhs ^ rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator^(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs ^ rhs._00, lhs ^ rhs._01, lhs ^ rhs._02, lhs ^ rhs._03, lhs ^ rhs._10, lhs ^ rhs._11, lhs ^ rhs._12, lhs ^ rhs._13, lhs ^ rhs._20, lhs ^ rhs._21, lhs ^ rhs._22, lhs ^ rhs._23, lhs ^ rhs._30, lhs ^ rhs._31, lhs ^ rhs._32, lhs ^ rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator<<(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x << rhs.x, lhs.y << rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator<<(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x << rhs.x, lhs.y << rhs.y, lhs.z << rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator<<(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x << rhs.x, lhs.y << rhs.y, lhs.z << rhs.z, lhs.w << rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator<<(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x << rhs, lhs.y << rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator<<(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x << rhs, lhs.y << rhs, lhs.z << rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator<<(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x << rhs, lhs.y << rhs, lhs.z << rhs, lhs.w << rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator<<(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs << rhs.x, lhs << rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator<<(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs << rhs.x, lhs << rhs.y, lhs << rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator<<(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs << rhs.x, lhs << rhs.y, lhs << rhs.z, lhs << rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator<<(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 << rhs, lhs._01 << rhs, lhs._10 << rhs, lhs._11 << rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator<<(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 << rhs, lhs._01 << rhs, lhs._02 << rhs, lhs._10 << rhs, lhs._11 << rhs, lhs._12 << rhs, lhs._20 << rhs, lhs._21 << rhs, lhs._22 << rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator<<(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 << rhs, lhs._01 << rhs, lhs._02 << rhs, lhs._03 << rhs, lhs._10 << rhs, lhs._11 << rhs, lhs._12 << rhs, lhs._13 << rhs, lhs._20 << rhs, lhs._21 << rhs, lhs._22 << rhs, lhs._23 << rhs, lhs._30 << rhs, lhs._31 << rhs, lhs._32 << rhs, lhs._33 << rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator<<(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs << rhs._00, lhs << rhs._01, lhs << rhs._10, lhs << rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator<<(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs << rhs._00, lhs << rhs._01, lhs << rhs._02, lhs << rhs._10, lhs << rhs._11, lhs << rhs._12, lhs << rhs._20, lhs << rhs._21, lhs << rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator<<(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs << rhs._00, lhs << rhs._01, lhs << rhs._02, lhs << rhs._03, lhs << rhs._10, lhs << rhs._11, lhs << rhs._12, lhs << rhs._13, lhs << rhs._20, lhs << rhs._21, lhs << rhs._22, lhs << rhs._23, lhs << rhs._30, lhs << rhs._31, lhs << rhs._32, lhs << rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator>>(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x >> rhs.x, lhs.y >> rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator>>(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x >> rhs.x, lhs.y >> rhs.y, lhs.z >> rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator>>(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x >> rhs.x, lhs.y >> rhs.y, lhs.z >> rhs.z, lhs.w >> rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator>>(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x >> rhs, lhs.y >> rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator>>(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x >> rhs, lhs.y >> rhs, lhs.z >> rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator>>(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x >> rhs, lhs.y >> rhs, lhs.z >> rhs, lhs.w >> rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator>>(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs >> rhs.x, lhs >> rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator>>(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs >> rhs.x, lhs >> rhs.y, lhs >> rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator>>(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs >> rhs.x, lhs >> rhs.y, lhs >> rhs.z, lhs >> rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator>>(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 >> rhs, lhs._01 >> rhs, lhs._10 >> rhs, lhs._11 >> rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator>>(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 >> rhs, lhs._01 >> rhs, lhs._02 >> rhs, lhs._10 >> rhs, lhs._11 >> rhs, lhs._12 >> rhs, lhs._20 >> rhs, lhs._21 >> rhs, lhs._22 >> rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator>>(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 >> rhs, lhs._01 >> rhs, lhs._02 >> rhs, lhs._03 >> rhs, lhs._10 >> rhs, lhs._11 >> rhs, lhs._12 >> rhs, lhs._13 >> rhs, lhs._20 >> rhs, lhs._21 >> rhs, lhs._22 >> rhs, lhs._23 >> rhs, lhs._30 >> rhs, lhs._31 >> rhs, lhs._32 >> rhs, lhs._33 >> rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator>>(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs >> rhs._00, lhs >> rhs._01, lhs >> rhs._10, lhs >> rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator>>(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs >> rhs._00, lhs >> rhs._01, lhs >> rhs._02, lhs >> rhs._10, lhs >> rhs._11, lhs >> rhs._12, lhs >> rhs._20, lhs >> rhs._21, lhs >> rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator>>(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs >> rhs._00, lhs >> rhs._01, lhs >> rhs._02, lhs >> rhs._03, lhs >> rhs._10, lhs >> rhs._11, lhs >> rhs._12, lhs >> rhs._13, lhs >> rhs._20, lhs >> rhs._21, lhs >> rhs._22, lhs >> rhs._23, lhs >> rhs._30, lhs >> rhs._31, lhs >> rhs._32, lhs >> rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator&&(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x && rhs.x, lhs.y && rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator&&(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x && rhs.x, lhs.y && rhs.y, lhs.z && rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator&&(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x && rhs.x, lhs.y && rhs.y, lhs.z && rhs.z, lhs.w && rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator&&(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x && rhs, lhs.y && rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator&&(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x && rhs, lhs.y && rhs, lhs.z && rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator&&(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x && rhs, lhs.y && rhs, lhs.z && rhs, lhs.w && rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator&&(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs && rhs.x, lhs && rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator&&(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs && rhs.x, lhs && rhs.y, lhs && rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator&&(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs && rhs.x, lhs && rhs.y, lhs && rhs.z, lhs && rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator&&(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 && rhs, lhs._01 && rhs, lhs._10 && rhs, lhs._11 && rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator&&(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 && rhs, lhs._01 && rhs, lhs._02 && rhs, lhs._10 && rhs, lhs._11 && rhs, lhs._12 && rhs, lhs._20 && rhs, lhs._21 && rhs, lhs._22 && rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator&&(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 && rhs, lhs._01 && rhs, lhs._02 && rhs, lhs._03 && rhs, lhs._10 && rhs, lhs._11 && rhs, lhs._12 && rhs, lhs._13 && rhs, lhs._20 && rhs, lhs._21 && rhs, lhs._22 && rhs, lhs._23 && rhs, lhs._30 && rhs, lhs._31 && rhs, lhs._32 && rhs, lhs._33 && rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator&&(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs && rhs._00, lhs && rhs._01, lhs && rhs._10, lhs && rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator&&(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs && rhs._00, lhs && rhs._01, lhs && rhs._02, lhs && rhs._10, lhs && rhs._11, lhs && rhs._12, lhs && rhs._20, lhs && rhs._21, lhs && rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator&&(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs && rhs._00, lhs && rhs._01, lhs && rhs._02, lhs && rhs._03, lhs && rhs._10, lhs && rhs._11, lhs && rhs._12, lhs && rhs._13, lhs && rhs._20, lhs && rhs._21, lhs && rhs._22, lhs && rhs._23, lhs && rhs._30, lhs && rhs._31, lhs && rhs._32, lhs && rhs._33); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator||(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs.x || rhs.x, lhs.y || rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator||(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs.x || rhs.x, lhs.y || rhs.y, lhs.z || rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator||(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs.x || rhs.x, lhs.y || rhs.y, lhs.z || rhs.z, lhs.w || rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator||(star::vec<T, 2> lhs, T rhs) noexcept { return star::vec<T, 2>(lhs.x || rhs, lhs.y || rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator||(star::vec<T, 3> lhs, T rhs) noexcept { return star::vec<T, 3>(lhs.x || rhs, lhs.y || rhs, lhs.z || rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator||(star::vec<T, 4> lhs, T rhs) noexcept { return star::vec<T, 4>(lhs.x || rhs, lhs.y || rhs, lhs.z || rhs, lhs.w || rhs); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> operator||(T lhs, star::vec<T, 2> rhs) noexcept { return star::vec<T, 2>(lhs || rhs.x, lhs || rhs.y); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> operator||(T lhs, star::vec<T, 3> rhs) noexcept { return star::vec<T, 3>(lhs || rhs.x, lhs || rhs.y, lhs || rhs.z); }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> operator||(T lhs, star::vec<T, 4> rhs) noexcept { return star::vec<T, 4>(lhs || rhs.x, lhs || rhs.y, lhs || rhs.z, lhs || rhs.w); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator||(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::mat<T, 2>(lhs._00 || rhs, lhs._01 || rhs, lhs._10 || rhs, lhs._11 || rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator||(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::mat<T, 3>(lhs._00 || rhs, lhs._01 || rhs, lhs._02 || rhs, lhs._10 || rhs, lhs._11 || rhs, lhs._12 || rhs, lhs._20 || rhs, lhs._21 || rhs, lhs._22 || rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator||(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::mat<T, 4>(lhs._00 || rhs, lhs._01 || rhs, lhs._02 || rhs, lhs._03 || rhs, lhs._10 || rhs, lhs._11 || rhs, lhs._12 || rhs, lhs._13 || rhs, lhs._20 || rhs, lhs._21 || rhs, lhs._22 || rhs, lhs._23 || rhs, lhs._30 || rhs, lhs._31 || rhs, lhs._32 || rhs, lhs._33 || rhs); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> operator||(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::mat<T, 2>(lhs || rhs._00, lhs || rhs._01, lhs || rhs._10, lhs || rhs._11); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> operator||(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::mat<T, 3>(lhs || rhs._00, lhs || rhs._01, lhs || rhs._02, lhs || rhs._10, lhs || rhs._11, lhs || rhs._12, lhs || rhs._20, lhs || rhs._21, lhs || rhs._22); }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> operator||(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::mat<T, 4>(lhs || rhs._00, lhs || rhs._01, lhs || rhs._02, lhs || rhs._03, lhs || rhs._10, lhs || rhs._11, lhs || rhs._12, lhs || rhs._13, lhs || rhs._20, lhs || rhs._21, lhs || rhs._22, lhs || rhs._23, lhs || rhs._30, lhs || rhs._31, lhs || rhs._32, lhs || rhs._33); }

template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator+=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x += rhs.x; lhs.y += rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator+=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x += rhs.x; lhs.y += rhs.y; lhs.z += rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator+=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x += rhs.x; lhs.y += rhs.y; lhs.z += rhs.z; lhs.w += rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator+=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x += rhs; lhs.y += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator+=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x += rhs; lhs.y += rhs; lhs.z += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator+=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x += rhs; lhs.y += rhs; lhs.z += rhs; lhs.w += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator+=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 += rhs; lhs._01 += rhs; lhs._10 += rhs; lhs._11 += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator+=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 += rhs; lhs._01 += rhs; lhs._02 += rhs; lhs._10 += rhs; lhs._11 += rhs; lhs._12 += rhs; lhs._20 += rhs; lhs._21 += rhs; lhs._22 += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator+=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 += rhs; lhs._01 += rhs; lhs._02 += rhs; lhs._03 += rhs; lhs._10 += rhs; lhs._11 += rhs; lhs._12 += rhs; lhs._13 += rhs; lhs._20 += rhs; lhs._21 += rhs; lhs._22 += rhs; lhs._23 += rhs; lhs._30 += rhs; lhs._31 += rhs; lhs._32 += rhs; lhs._33 += rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator-=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x -= rhs.x; lhs.y -= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator-=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x -= rhs.x; lhs.y -= rhs.y; lhs.z -= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator-=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x -= rhs.x; lhs.y -= rhs.y; lhs.z -= rhs.z; lhs.w -= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator-=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x -= rhs; lhs.y -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator-=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x -= rhs; lhs.y -= rhs; lhs.z -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator-=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x -= rhs; lhs.y -= rhs; lhs.z -= rhs; lhs.w -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator-=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 -= rhs; lhs._01 -= rhs; lhs._10 -= rhs; lhs._11 -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator-=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 -= rhs; lhs._01 -= rhs; lhs._02 -= rhs; lhs._10 -= rhs; lhs._11 -= rhs; lhs._12 -= rhs; lhs._20 -= rhs; lhs._21 -= rhs; lhs._22 -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator-=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 -= rhs; lhs._01 -= rhs; lhs._02 -= rhs; lhs._03 -= rhs; lhs._10 -= rhs; lhs._11 -= rhs; lhs._12 -= rhs; lhs._13 -= rhs; lhs._20 -= rhs; lhs._21 -= rhs; lhs._22 -= rhs; lhs._23 -= rhs; lhs._30 -= rhs; lhs._31 -= rhs; lhs._32 -= rhs; lhs._33 -= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator*=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x *= rhs.x; lhs.y *= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator*=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x *= rhs.x; lhs.y *= rhs.y; lhs.z *= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator*=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x *= rhs.x; lhs.y *= rhs.y; lhs.z *= rhs.z; lhs.w *= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator*=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x *= rhs; lhs.y *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator*=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x *= rhs; lhs.y *= rhs; lhs.z *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator*=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x *= rhs; lhs.y *= rhs; lhs.z *= rhs; lhs.w *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator*=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 *= rhs; lhs._01 *= rhs; lhs._10 *= rhs; lhs._11 *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator*=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 *= rhs; lhs._01 *= rhs; lhs._02 *= rhs; lhs._10 *= rhs; lhs._11 *= rhs; lhs._12 *= rhs; lhs._20 *= rhs; lhs._21 *= rhs; lhs._22 *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator*=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 *= rhs; lhs._01 *= rhs; lhs._02 *= rhs; lhs._03 *= rhs; lhs._10 *= rhs; lhs._11 *= rhs; lhs._12 *= rhs; lhs._13 *= rhs; lhs._20 *= rhs; lhs._21 *= rhs; lhs._22 *= rhs; lhs._23 *= rhs; lhs._30 *= rhs; lhs._31 *= rhs; lhs._32 *= rhs; lhs._33 *= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator/=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x /= rhs.x; lhs.y /= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator/=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x /= rhs.x; lhs.y /= rhs.y; lhs.z /= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator/=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x /= rhs.x; lhs.y /= rhs.y; lhs.z /= rhs.z; lhs.w /= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator/=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x /= rhs; lhs.y /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator/=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x /= rhs; lhs.y /= rhs; lhs.z /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator/=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x /= rhs; lhs.y /= rhs; lhs.z /= rhs; lhs.w /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator/=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 /= rhs; lhs._01 /= rhs; lhs._10 /= rhs; lhs._11 /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator/=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 /= rhs; lhs._01 /= rhs; lhs._02 /= rhs; lhs._10 /= rhs; lhs._11 /= rhs; lhs._12 /= rhs; lhs._20 /= rhs; lhs._21 /= rhs; lhs._22 /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator/=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 /= rhs; lhs._01 /= rhs; lhs._02 /= rhs; lhs._03 /= rhs; lhs._10 /= rhs; lhs._11 /= rhs; lhs._12 /= rhs; lhs._13 /= rhs; lhs._20 /= rhs; lhs._21 /= rhs; lhs._22 /= rhs; lhs._23 /= rhs; lhs._30 /= rhs; lhs._31 /= rhs; lhs._32 /= rhs; lhs._33 /= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator%=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x %= rhs.x; lhs.y %= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator%=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x %= rhs.x; lhs.y %= rhs.y; lhs.z %= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator%=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x %= rhs.x; lhs.y %= rhs.y; lhs.z %= rhs.z; lhs.w %= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator%=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x %= rhs; lhs.y %= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator%=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x %= rhs; lhs.y %= rhs; lhs.z %= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator%=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x %= rhs; lhs.y %= rhs; lhs.z %= rhs; lhs.w %= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator%=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 %= rhs; lhs._01 %= rhs; lhs._10 %= rhs; lhs._11 %= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator%=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 %= rhs; lhs._01 %= rhs; lhs._02 %= rhs; lhs._10 %= rhs; lhs._11 %= rhs; lhs._12 %= rhs; lhs._20 %= rhs; lhs._21 %= rhs; lhs._22 %= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator%=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 %= rhs; lhs._01 %= rhs; lhs._02 %= rhs; lhs._03 %= rhs; lhs._10 %= rhs; lhs._11 %= rhs; lhs._12 %= rhs; lhs._13 %= rhs; lhs._20 %= rhs; lhs._21 %= rhs; lhs._22 %= rhs; lhs._23 %= rhs; lhs._30 %= rhs; lhs._31 %= rhs; lhs._32 %= rhs; lhs._33 %= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator&=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x &= rhs.x; lhs.y &= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator&=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x &= rhs.x; lhs.y &= rhs.y; lhs.z &= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator&=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x &= rhs.x; lhs.y &= rhs.y; lhs.z &= rhs.z; lhs.w &= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator&=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x &= rhs; lhs.y &= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator&=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x &= rhs; lhs.y &= rhs; lhs.z &= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator&=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x &= rhs; lhs.y &= rhs; lhs.z &= rhs; lhs.w &= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator&=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 &= rhs; lhs._01 &= rhs; lhs._10 &= rhs; lhs._11 &= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator&=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 &= rhs; lhs._01 &= rhs; lhs._02 &= rhs; lhs._10 &= rhs; lhs._11 &= rhs; lhs._12 &= rhs; lhs._20 &= rhs; lhs._21 &= rhs; lhs._22 &= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator&=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 &= rhs; lhs._01 &= rhs; lhs._02 &= rhs; lhs._03 &= rhs; lhs._10 &= rhs; lhs._11 &= rhs; lhs._12 &= rhs; lhs._13 &= rhs; lhs._20 &= rhs; lhs._21 &= rhs; lhs._22 &= rhs; lhs._23 &= rhs; lhs._30 &= rhs; lhs._31 &= rhs; lhs._32 &= rhs; lhs._33 &= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator|=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x |= rhs.x; lhs.y |= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator|=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x |= rhs.x; lhs.y |= rhs.y; lhs.z |= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator|=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x |= rhs.x; lhs.y |= rhs.y; lhs.z |= rhs.z; lhs.w |= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator|=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x |= rhs; lhs.y |= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator|=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x |= rhs; lhs.y |= rhs; lhs.z |= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator|=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x |= rhs; lhs.y |= rhs; lhs.z |= rhs; lhs.w |= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator|=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 |= rhs; lhs._01 |= rhs; lhs._10 |= rhs; lhs._11 |= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator|=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 |= rhs; lhs._01 |= rhs; lhs._02 |= rhs; lhs._10 |= rhs; lhs._11 |= rhs; lhs._12 |= rhs; lhs._20 |= rhs; lhs._21 |= rhs; lhs._22 |= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator|=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 |= rhs; lhs._01 |= rhs; lhs._02 |= rhs; lhs._03 |= rhs; lhs._10 |= rhs; lhs._11 |= rhs; lhs._12 |= rhs; lhs._13 |= rhs; lhs._20 |= rhs; lhs._21 |= rhs; lhs._22 |= rhs; lhs._23 |= rhs; lhs._30 |= rhs; lhs._31 |= rhs; lhs._32 |= rhs; lhs._33 |= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator^=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x ^= rhs.x; lhs.y ^= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator^=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x ^= rhs.x; lhs.y ^= rhs.y; lhs.z ^= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator^=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x ^= rhs.x; lhs.y ^= rhs.y; lhs.z ^= rhs.z; lhs.w ^= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator^=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x ^= rhs; lhs.y ^= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator^=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x ^= rhs; lhs.y ^= rhs; lhs.z ^= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator^=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x ^= rhs; lhs.y ^= rhs; lhs.z ^= rhs; lhs.w ^= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator^=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 ^= rhs; lhs._01 ^= rhs; lhs._10 ^= rhs; lhs._11 ^= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator^=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 ^= rhs; lhs._01 ^= rhs; lhs._02 ^= rhs; lhs._10 ^= rhs; lhs._11 ^= rhs; lhs._12 ^= rhs; lhs._20 ^= rhs; lhs._21 ^= rhs; lhs._22 ^= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator^=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 ^= rhs; lhs._01 ^= rhs; lhs._02 ^= rhs; lhs._03 ^= rhs; lhs._10 ^= rhs; lhs._11 ^= rhs; lhs._12 ^= rhs; lhs._13 ^= rhs; lhs._20 ^= rhs; lhs._21 ^= rhs; lhs._22 ^= rhs; lhs._23 ^= rhs; lhs._30 ^= rhs; lhs._31 ^= rhs; lhs._32 ^= rhs; lhs._33 ^= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator<<=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x <<= rhs.x; lhs.y <<= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator<<=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x <<= rhs.x; lhs.y <<= rhs.y; lhs.z <<= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator<<=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x <<= rhs.x; lhs.y <<= rhs.y; lhs.z <<= rhs.z; lhs.w <<= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator<<=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x <<= rhs; lhs.y <<= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator<<=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x <<= rhs; lhs.y <<= rhs; lhs.z <<= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator<<=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x <<= rhs; lhs.y <<= rhs; lhs.z <<= rhs; lhs.w <<= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator<<=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 <<= rhs; lhs._01 <<= rhs; lhs._10 <<= rhs; lhs._11 <<= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator<<=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 <<= rhs; lhs._01 <<= rhs; lhs._02 <<= rhs; lhs._10 <<= rhs; lhs._11 <<= rhs; lhs._12 <<= rhs; lhs._20 <<= rhs; lhs._21 <<= rhs; lhs._22 <<= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator<<=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 <<= rhs; lhs._01 <<= rhs; lhs._02 <<= rhs; lhs._03 <<= rhs; lhs._10 <<= rhs; lhs._11 <<= rhs; lhs._12 <<= rhs; lhs._13 <<= rhs; lhs._20 <<= rhs; lhs._21 <<= rhs; lhs._22 <<= rhs; lhs._23 <<= rhs; lhs._30 <<= rhs; lhs._31 <<= rhs; lhs._32 <<= rhs; lhs._33 <<= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator>>=(star::vec<T, 2>& lhs, star::vec<T, 2> rhs) noexcept { lhs.x >>= rhs.x; lhs.y >>= rhs.y; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator>>=(star::vec<T, 3>& lhs, star::vec<T, 3> rhs) noexcept { lhs.x >>= rhs.x; lhs.y >>= rhs.y; lhs.z >>= rhs.z; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator>>=(star::vec<T, 4>& lhs, star::vec<T, 4> rhs) noexcept { lhs.x >>= rhs.x; lhs.y >>= rhs.y; lhs.z >>= rhs.z; lhs.w >>= rhs.w; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 2>& operator>>=(star::vec<T, 2>& lhs, T rhs) noexcept { lhs.x >>= rhs; lhs.y >>= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 3>& operator>>=(star::vec<T, 3>& lhs, T rhs) noexcept { lhs.x >>= rhs; lhs.y >>= rhs; lhs.z >>= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::vec<T, 4>& operator>>=(star::vec<T, 4>& lhs, T rhs) noexcept { lhs.x >>= rhs; lhs.y >>= rhs; lhs.z >>= rhs; lhs.w >>= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 2>& operator>>=(star::mat<T, 2>& lhs, T rhs) noexcept { lhs._00 >>= rhs; lhs._01 >>= rhs; lhs._10 >>= rhs; lhs._11 >>= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 3>& operator>>=(star::mat<T, 3>& lhs, T rhs) noexcept { lhs._00 >>= rhs; lhs._01 >>= rhs; lhs._02 >>= rhs; lhs._10 >>= rhs; lhs._11 >>= rhs; lhs._12 >>= rhs; lhs._20 >>= rhs; lhs._21 >>= rhs; lhs._22 >>= rhs; return lhs; }
template<typename T> STAR_FUNCTION constexpr star::mat<T, 4>& operator>>=(star::mat<T, 4>& lhs, T rhs) noexcept { lhs._00 >>= rhs; lhs._01 >>= rhs; lhs._02 >>= rhs; lhs._03 >>= rhs; lhs._10 >>= rhs; lhs._11 >>= rhs; lhs._12 >>= rhs; lhs._13 >>= rhs; lhs._20 >>= rhs; lhs._21 >>= rhs; lhs._22 >>= rhs; lhs._23 >>= rhs; lhs._30 >>= rhs; lhs._31 >>= rhs; lhs._32 >>= rhs; lhs._33 >>= rhs; return lhs; }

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

namespace star {

	template<typename T> STAR_FUNCTION constexpr bool smallerThan(T lhs, T rhs) noexcept { return lhs < rhs; }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 smallerThan(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs.x < rhs.x, lhs.y < rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 smallerThan(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs.x < rhs.x, lhs.y < rhs.y, lhs.z < rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 smallerThan(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs.x < rhs.x, lhs.y < rhs.y, lhs.z < rhs.z, lhs.w < rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 smallerThan(star::vec<T, 2> lhs, T rhs) noexcept { return star::bvec2(lhs.x < rhs, lhs.y < rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 smallerThan(star::vec<T, 3> lhs, T rhs) noexcept { return star::bvec3(lhs.x < rhs, lhs.y < rhs, lhs.z < rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 smallerThan(star::vec<T, 4> lhs, T rhs) noexcept { return star::bvec4(lhs.x < rhs, lhs.y < rhs, lhs.z < rhs, lhs.w < rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 smallerThan(T lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs < rhs.x, lhs < rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 smallerThan(T lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs < rhs.x, lhs < rhs.y, lhs < rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 smallerThan(T lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs < rhs.x, lhs < rhs.y, lhs < rhs.z, lhs < rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 smallerThan(const star::mat<T, 2>& lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs._00 < rhs._00, lhs._01 < rhs._01, lhs._10 < rhs._10, lhs._11 < rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 smallerThan(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs._00 < rhs._00, lhs._01 < rhs._01, lhs._02 < rhs._02, lhs._10 < rhs._10, lhs._11 < rhs._11, lhs._12 < rhs._12, lhs._20 < rhs._20, lhs._21 < rhs._21, lhs._22 < rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 smallerThan(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs._00 < rhs._00, lhs._01 < rhs._01, lhs._02 < rhs._02, lhs._03 < rhs._03, lhs._10 < rhs._10, lhs._11 < rhs._11, lhs._12 < rhs._12, lhs._13 < rhs._13, lhs._20 < rhs._20, lhs._21 < rhs._21, lhs._22 < rhs._22, lhs._23 < rhs._23, lhs._30 < rhs._30, lhs._31 < rhs._31, lhs._32 < rhs._32, lhs._33 < rhs._33); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 smallerThan(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::bmat2(lhs._00 < rhs, lhs._01 < rhs, lhs._10 < rhs, lhs._11 < rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 smallerThan(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::bmat3(lhs._00 < rhs, lhs._01 < rhs, lhs._02 < rhs, lhs._10 < rhs, lhs._11 < rhs, lhs._12 < rhs, lhs._20 < rhs, lhs._21 < rhs, lhs._22 < rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 smallerThan(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::bmat4(lhs._00 < rhs, lhs._01 < rhs, lhs._02 < rhs, lhs._03 < rhs, lhs._10 < rhs, lhs._11 < rhs, lhs._12 < rhs, lhs._13 < rhs, lhs._20 < rhs, lhs._21 < rhs, lhs._22 < rhs, lhs._23 < rhs, lhs._30 < rhs, lhs._31 < rhs, lhs._32 < rhs, lhs._33 < rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 smallerThan(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs < rhs._00, lhs < rhs._01, lhs < rhs._10, lhs < rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 smallerThan(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs < rhs._00, lhs < rhs._01, lhs < rhs._02, lhs < rhs._10, lhs < rhs._11, lhs < rhs._12, lhs < rhs._20, lhs < rhs._21, lhs < rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 smallerThan(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs < rhs._00, lhs < rhs._01, lhs < rhs._02, lhs < rhs._03, lhs < rhs._10, lhs < rhs._11, lhs < rhs._12, lhs < rhs._13, lhs < rhs._20, lhs < rhs._21, lhs < rhs._22, lhs < rhs._23, lhs < rhs._30, lhs < rhs._31, lhs < rhs._32, lhs < rhs._33); }
	template<typename T> STAR_FUNCTION constexpr bool greaterThan(T lhs, T rhs) noexcept { return lhs > rhs; }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 greaterThan(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs.x > rhs.x, lhs.y > rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 greaterThan(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs.x > rhs.x, lhs.y > rhs.y, lhs.z > rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 greaterThan(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs.x > rhs.x, lhs.y > rhs.y, lhs.z > rhs.z, lhs.w > rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 greaterThan(star::vec<T, 2> lhs, T rhs) noexcept { return star::bvec2(lhs.x > rhs, lhs.y > rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 greaterThan(star::vec<T, 3> lhs, T rhs) noexcept { return star::bvec3(lhs.x > rhs, lhs.y > rhs, lhs.z > rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 greaterThan(star::vec<T, 4> lhs, T rhs) noexcept { return star::bvec4(lhs.x > rhs, lhs.y > rhs, lhs.z > rhs, lhs.w > rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 greaterThan(T lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs > rhs.x, lhs > rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 greaterThan(T lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs > rhs.x, lhs > rhs.y, lhs > rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 greaterThan(T lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs > rhs.x, lhs > rhs.y, lhs > rhs.z, lhs > rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 greaterThan(const star::mat<T, 2>& lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs._00 > rhs._00, lhs._01 > rhs._01, lhs._10 > rhs._10, lhs._11 > rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 greaterThan(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs._00 > rhs._00, lhs._01 > rhs._01, lhs._02 > rhs._02, lhs._10 > rhs._10, lhs._11 > rhs._11, lhs._12 > rhs._12, lhs._20 > rhs._20, lhs._21 > rhs._21, lhs._22 > rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 greaterThan(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs._00 > rhs._00, lhs._01 > rhs._01, lhs._02 > rhs._02, lhs._03 > rhs._03, lhs._10 > rhs._10, lhs._11 > rhs._11, lhs._12 > rhs._12, lhs._13 > rhs._13, lhs._20 > rhs._20, lhs._21 > rhs._21, lhs._22 > rhs._22, lhs._23 > rhs._23, lhs._30 > rhs._30, lhs._31 > rhs._31, lhs._32 > rhs._32, lhs._33 > rhs._33); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 greaterThan(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::bmat2(lhs._00 > rhs, lhs._01 > rhs, lhs._10 > rhs, lhs._11 > rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 greaterThan(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::bmat3(lhs._00 > rhs, lhs._01 > rhs, lhs._02 > rhs, lhs._10 > rhs, lhs._11 > rhs, lhs._12 > rhs, lhs._20 > rhs, lhs._21 > rhs, lhs._22 > rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 greaterThan(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::bmat4(lhs._00 > rhs, lhs._01 > rhs, lhs._02 > rhs, lhs._03 > rhs, lhs._10 > rhs, lhs._11 > rhs, lhs._12 > rhs, lhs._13 > rhs, lhs._20 > rhs, lhs._21 > rhs, lhs._22 > rhs, lhs._23 > rhs, lhs._30 > rhs, lhs._31 > rhs, lhs._32 > rhs, lhs._33 > rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 greaterThan(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs > rhs._00, lhs > rhs._01, lhs > rhs._10, lhs > rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 greaterThan(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs > rhs._00, lhs > rhs._01, lhs > rhs._02, lhs > rhs._10, lhs > rhs._11, lhs > rhs._12, lhs > rhs._20, lhs > rhs._21, lhs > rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 greaterThan(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs > rhs._00, lhs > rhs._01, lhs > rhs._02, lhs > rhs._03, lhs > rhs._10, lhs > rhs._11, lhs > rhs._12, lhs > rhs._13, lhs > rhs._20, lhs > rhs._21, lhs > rhs._22, lhs > rhs._23, lhs > rhs._30, lhs > rhs._31, lhs > rhs._32, lhs > rhs._33); }
	template<typename T> STAR_FUNCTION constexpr bool smallerThanEqual(T lhs, T rhs) noexcept { return lhs <= rhs; }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 smallerThanEqual(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs.x <= rhs.x, lhs.y <= rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 smallerThanEqual(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs.x <= rhs.x, lhs.y <= rhs.y, lhs.z <= rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 smallerThanEqual(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs.x <= rhs.x, lhs.y <= rhs.y, lhs.z <= rhs.z, lhs.w <= rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 smallerThanEqual(star::vec<T, 2> lhs, T rhs) noexcept { return star::bvec2(lhs.x <= rhs, lhs.y <= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 smallerThanEqual(star::vec<T, 3> lhs, T rhs) noexcept { return star::bvec3(lhs.x <= rhs, lhs.y <= rhs, lhs.z <= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 smallerThanEqual(star::vec<T, 4> lhs, T rhs) noexcept { return star::bvec4(lhs.x <= rhs, lhs.y <= rhs, lhs.z <= rhs, lhs.w <= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 smallerThanEqual(T lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs <= rhs.x, lhs <= rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 smallerThanEqual(T lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs <= rhs.x, lhs <= rhs.y, lhs <= rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 smallerThanEqual(T lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs <= rhs.x, lhs <= rhs.y, lhs <= rhs.z, lhs <= rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 smallerThanEqual(const star::mat<T, 2>& lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs._00 <= rhs._00, lhs._01 <= rhs._01, lhs._10 <= rhs._10, lhs._11 <= rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 smallerThanEqual(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs._00 <= rhs._00, lhs._01 <= rhs._01, lhs._02 <= rhs._02, lhs._10 <= rhs._10, lhs._11 <= rhs._11, lhs._12 <= rhs._12, lhs._20 <= rhs._20, lhs._21 <= rhs._21, lhs._22 <= rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 smallerThanEqual(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs._00 <= rhs._00, lhs._01 <= rhs._01, lhs._02 <= rhs._02, lhs._03 <= rhs._03, lhs._10 <= rhs._10, lhs._11 <= rhs._11, lhs._12 <= rhs._12, lhs._13 <= rhs._13, lhs._20 <= rhs._20, lhs._21 <= rhs._21, lhs._22 <= rhs._22, lhs._23 <= rhs._23, lhs._30 <= rhs._30, lhs._31 <= rhs._31, lhs._32 <= rhs._32, lhs._33 <= rhs._33); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 smallerThanEqual(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::bmat2(lhs._00 <= rhs, lhs._01 <= rhs, lhs._10 <= rhs, lhs._11 <= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 smallerThanEqual(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::bmat3(lhs._00 <= rhs, lhs._01 <= rhs, lhs._02 <= rhs, lhs._10 <= rhs, lhs._11 <= rhs, lhs._12 <= rhs, lhs._20 <= rhs, lhs._21 <= rhs, lhs._22 <= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 smallerThanEqual(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::bmat4(lhs._00 <= rhs, lhs._01 <= rhs, lhs._02 <= rhs, lhs._03 <= rhs, lhs._10 <= rhs, lhs._11 <= rhs, lhs._12 <= rhs, lhs._13 <= rhs, lhs._20 <= rhs, lhs._21 <= rhs, lhs._22 <= rhs, lhs._23 <= rhs, lhs._30 <= rhs, lhs._31 <= rhs, lhs._32 <= rhs, lhs._33 <= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 smallerThanEqual(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs <= rhs._00, lhs <= rhs._01, lhs <= rhs._10, lhs <= rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 smallerThanEqual(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs <= rhs._00, lhs <= rhs._01, lhs <= rhs._02, lhs <= rhs._10, lhs <= rhs._11, lhs <= rhs._12, lhs <= rhs._20, lhs <= rhs._21, lhs <= rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 smallerThanEqual(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs <= rhs._00, lhs <= rhs._01, lhs <= rhs._02, lhs <= rhs._03, lhs <= rhs._10, lhs <= rhs._11, lhs <= rhs._12, lhs <= rhs._13, lhs <= rhs._20, lhs <= rhs._21, lhs <= rhs._22, lhs <= rhs._23, lhs <= rhs._30, lhs <= rhs._31, lhs <= rhs._32, lhs <= rhs._33); }
	template<typename T> STAR_FUNCTION constexpr bool greaterthanEqual(T lhs, T rhs) noexcept { return lhs >= rhs; }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 greaterthanEqual(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs.x >= rhs.x, lhs.y >= rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 greaterthanEqual(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs.x >= rhs.x, lhs.y >= rhs.y, lhs.z >= rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 greaterthanEqual(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs.x >= rhs.x, lhs.y >= rhs.y, lhs.z >= rhs.z, lhs.w >= rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 greaterthanEqual(star::vec<T, 2> lhs, T rhs) noexcept { return star::bvec2(lhs.x >= rhs, lhs.y >= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 greaterthanEqual(star::vec<T, 3> lhs, T rhs) noexcept { return star::bvec3(lhs.x >= rhs, lhs.y >= rhs, lhs.z >= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 greaterthanEqual(star::vec<T, 4> lhs, T rhs) noexcept { return star::bvec4(lhs.x >= rhs, lhs.y >= rhs, lhs.z >= rhs, lhs.w >= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 greaterthanEqual(T lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs >= rhs.x, lhs >= rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 greaterthanEqual(T lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs >= rhs.x, lhs >= rhs.y, lhs >= rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 greaterthanEqual(T lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs >= rhs.x, lhs >= rhs.y, lhs >= rhs.z, lhs >= rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 greaterthanEqual(const star::mat<T, 2>& lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs._00 >= rhs._00, lhs._01 >= rhs._01, lhs._10 >= rhs._10, lhs._11 >= rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 greaterthanEqual(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs._00 >= rhs._00, lhs._01 >= rhs._01, lhs._02 >= rhs._02, lhs._10 >= rhs._10, lhs._11 >= rhs._11, lhs._12 >= rhs._12, lhs._20 >= rhs._20, lhs._21 >= rhs._21, lhs._22 >= rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 greaterthanEqual(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs._00 >= rhs._00, lhs._01 >= rhs._01, lhs._02 >= rhs._02, lhs._03 >= rhs._03, lhs._10 >= rhs._10, lhs._11 >= rhs._11, lhs._12 >= rhs._12, lhs._13 >= rhs._13, lhs._20 >= rhs._20, lhs._21 >= rhs._21, lhs._22 >= rhs._22, lhs._23 >= rhs._23, lhs._30 >= rhs._30, lhs._31 >= rhs._31, lhs._32 >= rhs._32, lhs._33 >= rhs._33); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 greaterthanEqual(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::bmat2(lhs._00 >= rhs, lhs._01 >= rhs, lhs._10 >= rhs, lhs._11 >= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 greaterthanEqual(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::bmat3(lhs._00 >= rhs, lhs._01 >= rhs, lhs._02 >= rhs, lhs._10 >= rhs, lhs._11 >= rhs, lhs._12 >= rhs, lhs._20 >= rhs, lhs._21 >= rhs, lhs._22 >= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 greaterthanEqual(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::bmat4(lhs._00 >= rhs, lhs._01 >= rhs, lhs._02 >= rhs, lhs._03 >= rhs, lhs._10 >= rhs, lhs._11 >= rhs, lhs._12 >= rhs, lhs._13 >= rhs, lhs._20 >= rhs, lhs._21 >= rhs, lhs._22 >= rhs, lhs._23 >= rhs, lhs._30 >= rhs, lhs._31 >= rhs, lhs._32 >= rhs, lhs._33 >= rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 greaterthanEqual(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs >= rhs._00, lhs >= rhs._01, lhs >= rhs._10, lhs >= rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 greaterthanEqual(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs >= rhs._00, lhs >= rhs._01, lhs >= rhs._02, lhs >= rhs._10, lhs >= rhs._11, lhs >= rhs._12, lhs >= rhs._20, lhs >= rhs._21, lhs >= rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 greaterthanEqual(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs >= rhs._00, lhs >= rhs._01, lhs >= rhs._02, lhs >= rhs._03, lhs >= rhs._10, lhs >= rhs._11, lhs >= rhs._12, lhs >= rhs._13, lhs >= rhs._20, lhs >= rhs._21, lhs >= rhs._22, lhs >= rhs._23, lhs >= rhs._30, lhs >= rhs._31, lhs >= rhs._32, lhs >= rhs._33); }
	template<typename T> STAR_FUNCTION constexpr bool equal(T lhs, T rhs) noexcept { return lhs == rhs; }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 equal(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs.x == rhs.x, lhs.y == rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 equal(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs.x == rhs.x, lhs.y == rhs.y, lhs.z == rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 equal(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs.x == rhs.x, lhs.y == rhs.y, lhs.z == rhs.z, lhs.w == rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 equal(star::vec<T, 2> lhs, T rhs) noexcept { return star::bvec2(lhs.x == rhs, lhs.y == rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 equal(star::vec<T, 3> lhs, T rhs) noexcept { return star::bvec3(lhs.x == rhs, lhs.y == rhs, lhs.z == rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 equal(star::vec<T, 4> lhs, T rhs) noexcept { return star::bvec4(lhs.x == rhs, lhs.y == rhs, lhs.z == rhs, lhs.w == rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 equal(T lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs == rhs.x, lhs == rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 equal(T lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs == rhs.x, lhs == rhs.y, lhs == rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 equal(T lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs == rhs.x, lhs == rhs.y, lhs == rhs.z, lhs == rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 equal(const star::mat<T, 2>& lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs._00 == rhs._00, lhs._01 == rhs._01, lhs._10 == rhs._10, lhs._11 == rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 equal(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs._00 == rhs._00, lhs._01 == rhs._01, lhs._02 == rhs._02, lhs._10 == rhs._10, lhs._11 == rhs._11, lhs._12 == rhs._12, lhs._20 == rhs._20, lhs._21 == rhs._21, lhs._22 == rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 equal(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs._00 == rhs._00, lhs._01 == rhs._01, lhs._02 == rhs._02, lhs._03 == rhs._03, lhs._10 == rhs._10, lhs._11 == rhs._11, lhs._12 == rhs._12, lhs._13 == rhs._13, lhs._20 == rhs._20, lhs._21 == rhs._21, lhs._22 == rhs._22, lhs._23 == rhs._23, lhs._30 == rhs._30, lhs._31 == rhs._31, lhs._32 == rhs._32, lhs._33 == rhs._33); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 equal(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::bmat2(lhs._00 == rhs, lhs._01 == rhs, lhs._10 == rhs, lhs._11 == rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 equal(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::bmat3(lhs._00 == rhs, lhs._01 == rhs, lhs._02 == rhs, lhs._10 == rhs, lhs._11 == rhs, lhs._12 == rhs, lhs._20 == rhs, lhs._21 == rhs, lhs._22 == rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 equal(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::bmat4(lhs._00 == rhs, lhs._01 == rhs, lhs._02 == rhs, lhs._03 == rhs, lhs._10 == rhs, lhs._11 == rhs, lhs._12 == rhs, lhs._13 == rhs, lhs._20 == rhs, lhs._21 == rhs, lhs._22 == rhs, lhs._23 == rhs, lhs._30 == rhs, lhs._31 == rhs, lhs._32 == rhs, lhs._33 == rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 equal(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs == rhs._00, lhs == rhs._01, lhs == rhs._10, lhs == rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 equal(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs == rhs._00, lhs == rhs._01, lhs == rhs._02, lhs == rhs._10, lhs == rhs._11, lhs == rhs._12, lhs == rhs._20, lhs == rhs._21, lhs == rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 equal(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs == rhs._00, lhs == rhs._01, lhs == rhs._02, lhs == rhs._03, lhs == rhs._10, lhs == rhs._11, lhs == rhs._12, lhs == rhs._13, lhs == rhs._20, lhs == rhs._21, lhs == rhs._22, lhs == rhs._23, lhs == rhs._30, lhs == rhs._31, lhs == rhs._32, lhs == rhs._33); }
	template<typename T> STAR_FUNCTION constexpr bool notEqual(T lhs, T rhs) noexcept { return lhs != rhs; }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 notEqual(star::vec<T, 2> lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs.x != rhs.x, lhs.y != rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 notEqual(star::vec<T, 3> lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs.x != rhs.x, lhs.y != rhs.y, lhs.z != rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 notEqual(star::vec<T, 4> lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs.x != rhs.x, lhs.y != rhs.y, lhs.z != rhs.z, lhs.w != rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 notEqual(star::vec<T, 2> lhs, T rhs) noexcept { return star::bvec2(lhs.x != rhs, lhs.y != rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 notEqual(star::vec<T, 3> lhs, T rhs) noexcept { return star::bvec3(lhs.x != rhs, lhs.y != rhs, lhs.z != rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 notEqual(star::vec<T, 4> lhs, T rhs) noexcept { return star::bvec4(lhs.x != rhs, lhs.y != rhs, lhs.z != rhs, lhs.w != rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bvec2 notEqual(T lhs, star::vec<T, 2> rhs) noexcept { return star::bvec2(lhs != rhs.x, lhs != rhs.y); }
	template<typename T> STAR_FUNCTION constexpr star::bvec3 notEqual(T lhs, star::vec<T, 3> rhs) noexcept { return star::bvec3(lhs != rhs.x, lhs != rhs.y, lhs != rhs.z); }
	template<typename T> STAR_FUNCTION constexpr star::bvec4 notEqual(T lhs, star::vec<T, 4> rhs) noexcept { return star::bvec4(lhs != rhs.x, lhs != rhs.y, lhs != rhs.z, lhs != rhs.w); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 notEqual(const star::mat<T, 2>& lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs._00 != rhs._00, lhs._01 != rhs._01, lhs._10 != rhs._10, lhs._11 != rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 notEqual(const star::mat<T, 3>& lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs._00 != rhs._00, lhs._01 != rhs._01, lhs._02 != rhs._02, lhs._10 != rhs._10, lhs._11 != rhs._11, lhs._12 != rhs._12, lhs._20 != rhs._20, lhs._21 != rhs._21, lhs._22 != rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 notEqual(const star::mat<T, 4>& lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs._00 != rhs._00, lhs._01 != rhs._01, lhs._02 != rhs._02, lhs._03 != rhs._03, lhs._10 != rhs._10, lhs._11 != rhs._11, lhs._12 != rhs._12, lhs._13 != rhs._13, lhs._20 != rhs._20, lhs._21 != rhs._21, lhs._22 != rhs._22, lhs._23 != rhs._23, lhs._30 != rhs._30, lhs._31 != rhs._31, lhs._32 != rhs._32, lhs._33 != rhs._33); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 notEqual(const star::mat<T, 2>& lhs, T rhs) noexcept { return star::bmat2(lhs._00 != rhs, lhs._01 != rhs, lhs._10 != rhs, lhs._11 != rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 notEqual(const star::mat<T, 3>& lhs, T rhs) noexcept { return star::bmat3(lhs._00 != rhs, lhs._01 != rhs, lhs._02 != rhs, lhs._10 != rhs, lhs._11 != rhs, lhs._12 != rhs, lhs._20 != rhs, lhs._21 != rhs, lhs._22 != rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 notEqual(const star::mat<T, 4>& lhs, T rhs) noexcept { return star::bmat4(lhs._00 != rhs, lhs._01 != rhs, lhs._02 != rhs, lhs._03 != rhs, lhs._10 != rhs, lhs._11 != rhs, lhs._12 != rhs, lhs._13 != rhs, lhs._20 != rhs, lhs._21 != rhs, lhs._22 != rhs, lhs._23 != rhs, lhs._30 != rhs, lhs._31 != rhs, lhs._32 != rhs, lhs._33 != rhs); }
	template<typename T> STAR_FUNCTION constexpr star::bmat2 notEqual(T lhs, const star::mat<T, 2>& rhs) noexcept { return star::bmat2(lhs != rhs._00, lhs != rhs._01, lhs != rhs._10, lhs != rhs._11); }
	template<typename T> STAR_FUNCTION constexpr star::bmat3 notEqual(T lhs, const star::mat<T, 3>& rhs) noexcept { return star::bmat3(lhs != rhs._00, lhs != rhs._01, lhs != rhs._02, lhs != rhs._10, lhs != rhs._11, lhs != rhs._12, lhs != rhs._20, lhs != rhs._21, lhs != rhs._22); }
	template<typename T> STAR_FUNCTION constexpr star::bmat4 notEqual(T lhs, const star::mat<T, 4>& rhs) noexcept { return star::bmat4(lhs != rhs._00, lhs != rhs._01, lhs != rhs._02, lhs != rhs._03, lhs != rhs._10, lhs != rhs._11, lhs != rhs._12, lhs != rhs._13, lhs != rhs._20, lhs != rhs._21, lhs != rhs._22, lhs != rhs._23, lhs != rhs._30, lhs != rhs._31, lhs != rhs._32, lhs != rhs._33); }

	STAR_FUNCTION constexpr bool any(bool b) noexcept { return b; }
	STAR_FUNCTION constexpr bool any(star::bvec2 vec) noexcept { return vec.x || vec.y; }
	STAR_FUNCTION constexpr bool any(star::bvec3 vec) noexcept { return vec.x || vec.y || vec.z; }
	STAR_FUNCTION constexpr bool any(star::bvec4 vec) noexcept { return vec.x || vec.y || vec.z || vec.w; }
	STAR_FUNCTION constexpr bool any(const star::bmat2& mat) noexcept { return mat._00 || mat._01 || mat._10 || mat._11; }
	STAR_FUNCTION constexpr bool any(const star::bmat3& mat) noexcept { return mat._00 || mat._01 || mat._02 || mat._10 || mat._11 || mat._12 || mat._20 || mat._21 || mat._22; }
	STAR_FUNCTION constexpr bool any(const star::bmat4& mat) noexcept { return mat._00 || mat._01 || mat._02 || mat._03 || mat._10 || mat._11 || mat._12 || mat._13 || mat._20 || mat._21 || mat._22 || mat._23 || mat._30 || mat._31 || mat._32 || mat._33; }

	STAR_FUNCTION constexpr bool all(bool b) noexcept { return b; }
	STAR_FUNCTION constexpr bool all(star::bvec2 vec) noexcept { return vec.x && vec.y; }
	STAR_FUNCTION constexpr bool all(star::bvec3 vec) noexcept { return vec.x && vec.y && vec.z; }
	STAR_FUNCTION constexpr bool all(star::bvec4 vec) noexcept { return vec.x && vec.y && vec.z && vec.w; }
	STAR_FUNCTION constexpr bool all(const star::bmat2& mat) noexcept { return mat._00 && mat._01 && mat._10 && mat._11; }
	STAR_FUNCTION constexpr bool all(const star::bmat3& mat) noexcept { return mat._00 && mat._01 && mat._02 && mat._10 && mat._11 && mat._12 && mat._20 && mat._21 && mat._22; }
	STAR_FUNCTION constexpr bool all(const star::bmat4& mat) noexcept { return mat._00 && mat._01 && mat._02 && mat._03 && mat._10 && mat._11 && mat._12 && mat._13 && mat._20 && mat._21 && mat._22 && mat._23 && mat._30 && mat._31 && mat._32 && mat._33; }

	STAR_FUNCTION constexpr bool none(bool b) noexcept { return !b; }
	STAR_FUNCTION constexpr bool none(star::bvec2 vec) noexcept { return !(vec.x || vec.y); }
	STAR_FUNCTION constexpr bool none(star::bvec3 vec) noexcept { return !(vec.x || vec.y || vec.z); }
	STAR_FUNCTION constexpr bool none(star::bvec4 vec) noexcept { return !(vec.x || vec.y || vec.z || vec.w); }
	STAR_FUNCTION constexpr bool none(const star::bmat2& mat) noexcept { return !(mat._00 || mat._01 || mat._10 || mat._11); }
	STAR_FUNCTION constexpr bool none(const star::bmat3& mat) noexcept { return !(mat._00 || mat._01 || mat._02 || mat._10 || mat._11 || mat._12 || mat._20 || mat._21 || mat._22); }
	STAR_FUNCTION constexpr bool none(const star::bmat4& mat) noexcept { return !(mat._00 || mat._01 || mat._02 || mat._03 || mat._10 || mat._11 || mat._12 || mat._13 || mat._20 || mat._21 || mat._22 || mat._23 || mat._30 || mat._31 || mat._32 || mat._33); }

	template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> sign(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::sign(vec.x), star::sign(vec.y)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> sign(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::sign(vec.x), star::sign(vec.y), star::sign(vec.z)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> sign(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::sign(vec.x), star::sign(vec.y), star::sign(vec.z), star::sign(vec.w)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> sign(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::sign(mat._00), star::sign(mat._01), star::sign(mat._10), star::sign(mat._11)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> sign(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::sign(mat._00), star::sign(mat._01), star::sign(mat._02), star::sign(mat._10), star::sign(mat._11), star::sign(mat._12), star::sign(mat._20), star::sign(mat._21), star::sign(mat._22)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> sign(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::sign(mat._00), star::sign(mat._01), star::sign(mat._02), star::sign(mat._03), star::sign(mat._10), star::sign(mat._11), star::sign(mat._12), star::sign(mat._13), star::sign(mat._20), star::sign(mat._21), star::sign(mat._22), star::sign(mat._23), star::sign(mat._30), star::sign(mat._31), star::sign(mat._32), star::sign(mat._33)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> sqr(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::sqr(vec.x), star::sqr(vec.y)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> sqr(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::sqr(vec.x), star::sqr(vec.y), star::sqr(vec.z)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> sqr(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::sqr(vec.x), star::sqr(vec.y), star::sqr(vec.z), star::sqr(vec.w)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> sqr(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::sqr(mat._00), star::sqr(mat._01), star::sqr(mat._10), star::sqr(mat._11)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> sqr(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::sqr(mat._00), star::sqr(mat._01), star::sqr(mat._02), star::sqr(mat._10), star::sqr(mat._11), star::sqr(mat._12), star::sqr(mat._20), star::sqr(mat._21), star::sqr(mat._22)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> sqr(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::sqr(mat._00), star::sqr(mat._01), star::sqr(mat._02), star::sqr(mat._03), star::sqr(mat._10), star::sqr(mat._11), star::sqr(mat._12), star::sqr(mat._13), star::sqr(mat._20), star::sqr(mat._21), star::sqr(mat._22), star::sqr(mat._23), star::sqr(mat._30), star::sqr(mat._31), star::sqr(mat._32), star::sqr(mat._33)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> rcp(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::rcp(vec.x), star::rcp(vec.y)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> rcp(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::rcp(vec.x), star::rcp(vec.y), star::rcp(vec.z)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> rcp(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::rcp(vec.x), star::rcp(vec.y), star::rcp(vec.z), star::rcp(vec.w)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> rcp(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::rcp(mat._00), star::rcp(mat._01), star::rcp(mat._10), star::rcp(mat._11)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> rcp(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::rcp(mat._00), star::rcp(mat._01), star::rcp(mat._02), star::rcp(mat._10), star::rcp(mat._11), star::rcp(mat._12), star::rcp(mat._20), star::rcp(mat._21), star::rcp(mat._22)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> rcp(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::rcp(mat._00), star::rcp(mat._01), star::rcp(mat._02), star::rcp(mat._03), star::rcp(mat._10), star::rcp(mat._11), star::rcp(mat._12), star::rcp(mat._13), star::rcp(mat._20), star::rcp(mat._21), star::rcp(mat._22), star::rcp(mat._23), star::rcp(mat._30), star::rcp(mat._31), star::rcp(mat._32), star::rcp(mat._33)); }

	template<typename T> STAR_FUNCTION star::vec<T, 2> clamp01(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::clamp01(vec.x), star::clamp01(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> clamp01(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::clamp01(vec.x), star::clamp01(vec.y), star::clamp01(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> clamp01(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::clamp01(vec.x), star::clamp01(vec.y), star::clamp01(vec.z), star::clamp01(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> clamp01(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::clamp01(mat._00), star::clamp01(mat._01), star::clamp01(mat._10), star::clamp01(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> clamp01(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::clamp01(mat._00), star::clamp01(mat._01), star::clamp01(mat._02), star::clamp01(mat._10), star::clamp01(mat._11), star::clamp01(mat._12), star::clamp01(mat._20), star::clamp01(mat._21), star::clamp01(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> clamp01(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::clamp01(mat._00), star::clamp01(mat._01), star::clamp01(mat._02), star::clamp01(mat._03), star::clamp01(mat._10), star::clamp01(mat._11), star::clamp01(mat._12), star::clamp01(mat._13), star::clamp01(mat._20), star::clamp01(mat._21), star::clamp01(mat._22), star::clamp01(mat._23), star::clamp01(mat._30), star::clamp01(mat._31), star::clamp01(mat._32), star::clamp01(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> trunc(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::trunc(vec.x), star::trunc(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> trunc(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::trunc(vec.x), star::trunc(vec.y), star::trunc(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> trunc(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::trunc(vec.x), star::trunc(vec.y), star::trunc(vec.z), star::trunc(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> trunc(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::trunc(mat._00), star::trunc(mat._01), star::trunc(mat._10), star::trunc(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> trunc(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::trunc(mat._00), star::trunc(mat._01), star::trunc(mat._02), star::trunc(mat._10), star::trunc(mat._11), star::trunc(mat._12), star::trunc(mat._20), star::trunc(mat._21), star::trunc(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> trunc(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::trunc(mat._00), star::trunc(mat._01), star::trunc(mat._02), star::trunc(mat._03), star::trunc(mat._10), star::trunc(mat._11), star::trunc(mat._12), star::trunc(mat._13), star::trunc(mat._20), star::trunc(mat._21), star::trunc(mat._22), star::trunc(mat._23), star::trunc(mat._30), star::trunc(mat._31), star::trunc(mat._32), star::trunc(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> round(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::round(vec.x), star::round(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> round(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::round(vec.x), star::round(vec.y), star::round(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> round(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::round(vec.x), star::round(vec.y), star::round(vec.z), star::round(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> round(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::round(mat._00), star::round(mat._01), star::round(mat._10), star::round(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> round(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::round(mat._00), star::round(mat._01), star::round(mat._02), star::round(mat._10), star::round(mat._11), star::round(mat._12), star::round(mat._20), star::round(mat._21), star::round(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> round(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::round(mat._00), star::round(mat._01), star::round(mat._02), star::round(mat._03), star::round(mat._10), star::round(mat._11), star::round(mat._12), star::round(mat._13), star::round(mat._20), star::round(mat._21), star::round(mat._22), star::round(mat._23), star::round(mat._30), star::round(mat._31), star::round(mat._32), star::round(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> floor(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::floor(vec.x), star::floor(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> floor(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::floor(vec.x), star::floor(vec.y), star::floor(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> floor(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::floor(vec.x), star::floor(vec.y), star::floor(vec.z), star::floor(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> floor(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::floor(mat._00), star::floor(mat._01), star::floor(mat._10), star::floor(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> floor(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::floor(mat._00), star::floor(mat._01), star::floor(mat._02), star::floor(mat._10), star::floor(mat._11), star::floor(mat._12), star::floor(mat._20), star::floor(mat._21), star::floor(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> floor(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::floor(mat._00), star::floor(mat._01), star::floor(mat._02), star::floor(mat._03), star::floor(mat._10), star::floor(mat._11), star::floor(mat._12), star::floor(mat._13), star::floor(mat._20), star::floor(mat._21), star::floor(mat._22), star::floor(mat._23), star::floor(mat._30), star::floor(mat._31), star::floor(mat._32), star::floor(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> ceil(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::ceil(vec.x), star::ceil(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> ceil(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::ceil(vec.x), star::ceil(vec.y), star::ceil(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> ceil(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::ceil(vec.x), star::ceil(vec.y), star::ceil(vec.z), star::ceil(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> ceil(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::ceil(mat._00), star::ceil(mat._01), star::ceil(mat._10), star::ceil(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> ceil(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::ceil(mat._00), star::ceil(mat._01), star::ceil(mat._02), star::ceil(mat._10), star::ceil(mat._11), star::ceil(mat._12), star::ceil(mat._20), star::ceil(mat._21), star::ceil(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> ceil(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::ceil(mat._00), star::ceil(mat._01), star::ceil(mat._02), star::ceil(mat._03), star::ceil(mat._10), star::ceil(mat._11), star::ceil(mat._12), star::ceil(mat._13), star::ceil(mat._20), star::ceil(mat._21), star::ceil(mat._22), star::ceil(mat._23), star::ceil(mat._30), star::ceil(mat._31), star::ceil(mat._32), star::ceil(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fract(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fract(vec.x), star::fract(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fract(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fract(vec.x), star::fract(vec.y), star::fract(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fract(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fract(vec.x), star::fract(vec.y), star::fract(vec.z), star::fract(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fract(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fract(mat._00), star::fract(mat._01), star::fract(mat._10), star::fract(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fract(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fract(mat._00), star::fract(mat._01), star::fract(mat._02), star::fract(mat._10), star::fract(mat._11), star::fract(mat._12), star::fract(mat._20), star::fract(mat._21), star::fract(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fract(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fract(mat._00), star::fract(mat._01), star::fract(mat._02), star::fract(mat._03), star::fract(mat._10), star::fract(mat._11), star::fract(mat._12), star::fract(mat._13), star::fract(mat._20), star::fract(mat._21), star::fract(mat._22), star::fract(mat._23), star::fract(mat._30), star::fract(mat._31), star::fract(mat._32), star::fract(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> abs(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::abs(vec.x), star::abs(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> abs(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::abs(vec.x), star::abs(vec.y), star::abs(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> abs(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::abs(vec.x), star::abs(vec.y), star::abs(vec.z), star::abs(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> abs(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::abs(mat._00), star::abs(mat._01), star::abs(mat._10), star::abs(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> abs(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::abs(mat._00), star::abs(mat._01), star::abs(mat._02), star::abs(mat._10), star::abs(mat._11), star::abs(mat._12), star::abs(mat._20), star::abs(mat._21), star::abs(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> abs(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::abs(mat._00), star::abs(mat._01), star::abs(mat._02), star::abs(mat._03), star::abs(mat._10), star::abs(mat._11), star::abs(mat._12), star::abs(mat._13), star::abs(mat._20), star::abs(mat._21), star::abs(mat._22), star::abs(mat._23), star::abs(mat._30), star::abs(mat._31), star::abs(mat._32), star::abs(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> sqrt(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::sqrt(vec.x), star::sqrt(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> sqrt(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::sqrt(vec.x), star::sqrt(vec.y), star::sqrt(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> sqrt(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::sqrt(vec.x), star::sqrt(vec.y), star::sqrt(vec.z), star::sqrt(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> sqrt(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::sqrt(mat._00), star::sqrt(mat._01), star::sqrt(mat._10), star::sqrt(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> sqrt(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::sqrt(mat._00), star::sqrt(mat._01), star::sqrt(mat._02), star::sqrt(mat._10), star::sqrt(mat._11), star::sqrt(mat._12), star::sqrt(mat._20), star::sqrt(mat._21), star::sqrt(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> sqrt(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::sqrt(mat._00), star::sqrt(mat._01), star::sqrt(mat._02), star::sqrt(mat._03), star::sqrt(mat._10), star::sqrt(mat._11), star::sqrt(mat._12), star::sqrt(mat._13), star::sqrt(mat._20), star::sqrt(mat._21), star::sqrt(mat._22), star::sqrt(mat._23), star::sqrt(mat._30), star::sqrt(mat._31), star::sqrt(mat._32), star::sqrt(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> rsqrt(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::rsqrt(vec.x), star::rsqrt(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> rsqrt(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::rsqrt(vec.x), star::rsqrt(vec.y), star::rsqrt(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> rsqrt(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::rsqrt(vec.x), star::rsqrt(vec.y), star::rsqrt(vec.z), star::rsqrt(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> rsqrt(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::rsqrt(mat._00), star::rsqrt(mat._01), star::rsqrt(mat._10), star::rsqrt(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> rsqrt(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::rsqrt(mat._00), star::rsqrt(mat._01), star::rsqrt(mat._02), star::rsqrt(mat._10), star::rsqrt(mat._11), star::rsqrt(mat._12), star::rsqrt(mat._20), star::rsqrt(mat._21), star::rsqrt(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> rsqrt(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::rsqrt(mat._00), star::rsqrt(mat._01), star::rsqrt(mat._02), star::rsqrt(mat._03), star::rsqrt(mat._10), star::rsqrt(mat._11), star::rsqrt(mat._12), star::rsqrt(mat._13), star::rsqrt(mat._20), star::rsqrt(mat._21), star::rsqrt(mat._22), star::rsqrt(mat._23), star::rsqrt(mat._30), star::rsqrt(mat._31), star::rsqrt(mat._32), star::rsqrt(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> exp(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::exp(vec.x), star::exp(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> exp(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::exp(vec.x), star::exp(vec.y), star::exp(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> exp(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::exp(vec.x), star::exp(vec.y), star::exp(vec.z), star::exp(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> exp(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::exp(mat._00), star::exp(mat._01), star::exp(mat._10), star::exp(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> exp(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::exp(mat._00), star::exp(mat._01), star::exp(mat._02), star::exp(mat._10), star::exp(mat._11), star::exp(mat._12), star::exp(mat._20), star::exp(mat._21), star::exp(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> exp(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::exp(mat._00), star::exp(mat._01), star::exp(mat._02), star::exp(mat._03), star::exp(mat._10), star::exp(mat._11), star::exp(mat._12), star::exp(mat._13), star::exp(mat._20), star::exp(mat._21), star::exp(mat._22), star::exp(mat._23), star::exp(mat._30), star::exp(mat._31), star::exp(mat._32), star::exp(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> ln(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::ln(vec.x), star::ln(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> ln(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::ln(vec.x), star::ln(vec.y), star::ln(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> ln(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::ln(vec.x), star::ln(vec.y), star::ln(vec.z), star::ln(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> ln(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::ln(mat._00), star::ln(mat._01), star::ln(mat._10), star::ln(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> ln(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::ln(mat._00), star::ln(mat._01), star::ln(mat._02), star::ln(mat._10), star::ln(mat._11), star::ln(mat._12), star::ln(mat._20), star::ln(mat._21), star::ln(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> ln(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::ln(mat._00), star::ln(mat._01), star::ln(mat._02), star::ln(mat._03), star::ln(mat._10), star::ln(mat._11), star::ln(mat._12), star::ln(mat._13), star::ln(mat._20), star::ln(mat._21), star::ln(mat._22), star::ln(mat._23), star::ln(mat._30), star::ln(mat._31), star::ln(mat._32), star::ln(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> sin(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::sin(vec.x), star::sin(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> sin(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::sin(vec.x), star::sin(vec.y), star::sin(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> sin(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::sin(vec.x), star::sin(vec.y), star::sin(vec.z), star::sin(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> sin(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::sin(mat._00), star::sin(mat._01), star::sin(mat._10), star::sin(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> sin(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::sin(mat._00), star::sin(mat._01), star::sin(mat._02), star::sin(mat._10), star::sin(mat._11), star::sin(mat._12), star::sin(mat._20), star::sin(mat._21), star::sin(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> sin(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::sin(mat._00), star::sin(mat._01), star::sin(mat._02), star::sin(mat._03), star::sin(mat._10), star::sin(mat._11), star::sin(mat._12), star::sin(mat._13), star::sin(mat._20), star::sin(mat._21), star::sin(mat._22), star::sin(mat._23), star::sin(mat._30), star::sin(mat._31), star::sin(mat._32), star::sin(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> cos(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::cos(vec.x), star::cos(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> cos(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::cos(vec.x), star::cos(vec.y), star::cos(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> cos(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::cos(vec.x), star::cos(vec.y), star::cos(vec.z), star::cos(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> cos(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::cos(mat._00), star::cos(mat._01), star::cos(mat._10), star::cos(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> cos(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::cos(mat._00), star::cos(mat._01), star::cos(mat._02), star::cos(mat._10), star::cos(mat._11), star::cos(mat._12), star::cos(mat._20), star::cos(mat._21), star::cos(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> cos(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::cos(mat._00), star::cos(mat._01), star::cos(mat._02), star::cos(mat._03), star::cos(mat._10), star::cos(mat._11), star::cos(mat._12), star::cos(mat._13), star::cos(mat._20), star::cos(mat._21), star::cos(mat._22), star::cos(mat._23), star::cos(mat._30), star::cos(mat._31), star::cos(mat._32), star::cos(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> tan(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::tan(vec.x), star::tan(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> tan(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::tan(vec.x), star::tan(vec.y), star::tan(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> tan(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::tan(vec.x), star::tan(vec.y), star::tan(vec.z), star::tan(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> tan(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::tan(mat._00), star::tan(mat._01), star::tan(mat._10), star::tan(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> tan(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::tan(mat._00), star::tan(mat._01), star::tan(mat._02), star::tan(mat._10), star::tan(mat._11), star::tan(mat._12), star::tan(mat._20), star::tan(mat._21), star::tan(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> tan(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::tan(mat._00), star::tan(mat._01), star::tan(mat._02), star::tan(mat._03), star::tan(mat._10), star::tan(mat._11), star::tan(mat._12), star::tan(mat._13), star::tan(mat._20), star::tan(mat._21), star::tan(mat._22), star::tan(mat._23), star::tan(mat._30), star::tan(mat._31), star::tan(mat._32), star::tan(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> asin(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::asin(vec.x), star::asin(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> asin(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::asin(vec.x), star::asin(vec.y), star::asin(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> asin(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::asin(vec.x), star::asin(vec.y), star::asin(vec.z), star::asin(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> asin(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::asin(mat._00), star::asin(mat._01), star::asin(mat._10), star::asin(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> asin(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::asin(mat._00), star::asin(mat._01), star::asin(mat._02), star::asin(mat._10), star::asin(mat._11), star::asin(mat._12), star::asin(mat._20), star::asin(mat._21), star::asin(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> asin(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::asin(mat._00), star::asin(mat._01), star::asin(mat._02), star::asin(mat._03), star::asin(mat._10), star::asin(mat._11), star::asin(mat._12), star::asin(mat._13), star::asin(mat._20), star::asin(mat._21), star::asin(mat._22), star::asin(mat._23), star::asin(mat._30), star::asin(mat._31), star::asin(mat._32), star::asin(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> acos(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::acos(vec.x), star::acos(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> acos(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::acos(vec.x), star::acos(vec.y), star::acos(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> acos(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::acos(vec.x), star::acos(vec.y), star::acos(vec.z), star::acos(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> acos(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::acos(mat._00), star::acos(mat._01), star::acos(mat._10), star::acos(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> acos(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::acos(mat._00), star::acos(mat._01), star::acos(mat._02), star::acos(mat._10), star::acos(mat._11), star::acos(mat._12), star::acos(mat._20), star::acos(mat._21), star::acos(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> acos(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::acos(mat._00), star::acos(mat._01), star::acos(mat._02), star::acos(mat._03), star::acos(mat._10), star::acos(mat._11), star::acos(mat._12), star::acos(mat._13), star::acos(mat._20), star::acos(mat._21), star::acos(mat._22), star::acos(mat._23), star::acos(mat._30), star::acos(mat._31), star::acos(mat._32), star::acos(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> atan(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::atan(vec.x), star::atan(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> atan(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::atan(vec.x), star::atan(vec.y), star::atan(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> atan(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::atan(vec.x), star::atan(vec.y), star::atan(vec.z), star::atan(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> atan(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::atan(mat._00), star::atan(mat._01), star::atan(mat._10), star::atan(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> atan(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::atan(mat._00), star::atan(mat._01), star::atan(mat._02), star::atan(mat._10), star::atan(mat._11), star::atan(mat._12), star::atan(mat._20), star::atan(mat._21), star::atan(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> atan(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::atan(mat._00), star::atan(mat._01), star::atan(mat._02), star::atan(mat._03), star::atan(mat._10), star::atan(mat._11), star::atan(mat._12), star::atan(mat._13), star::atan(mat._20), star::atan(mat._21), star::atan(mat._22), star::atan(mat._23), star::atan(mat._30), star::atan(mat._31), star::atan(mat._32), star::atan(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> sinh(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::sinh(vec.x), star::sinh(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> sinh(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::sinh(vec.x), star::sinh(vec.y), star::sinh(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> sinh(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::sinh(vec.x), star::sinh(vec.y), star::sinh(vec.z), star::sinh(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> sinh(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::sinh(mat._00), star::sinh(mat._01), star::sinh(mat._10), star::sinh(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> sinh(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::sinh(mat._00), star::sinh(mat._01), star::sinh(mat._02), star::sinh(mat._10), star::sinh(mat._11), star::sinh(mat._12), star::sinh(mat._20), star::sinh(mat._21), star::sinh(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> sinh(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::sinh(mat._00), star::sinh(mat._01), star::sinh(mat._02), star::sinh(mat._03), star::sinh(mat._10), star::sinh(mat._11), star::sinh(mat._12), star::sinh(mat._13), star::sinh(mat._20), star::sinh(mat._21), star::sinh(mat._22), star::sinh(mat._23), star::sinh(mat._30), star::sinh(mat._31), star::sinh(mat._32), star::sinh(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> cosh(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::cosh(vec.x), star::cosh(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> cosh(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::cosh(vec.x), star::cosh(vec.y), star::cosh(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> cosh(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::cosh(vec.x), star::cosh(vec.y), star::cosh(vec.z), star::cosh(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> cosh(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::cosh(mat._00), star::cosh(mat._01), star::cosh(mat._10), star::cosh(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> cosh(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::cosh(mat._00), star::cosh(mat._01), star::cosh(mat._02), star::cosh(mat._10), star::cosh(mat._11), star::cosh(mat._12), star::cosh(mat._20), star::cosh(mat._21), star::cosh(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> cosh(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::cosh(mat._00), star::cosh(mat._01), star::cosh(mat._02), star::cosh(mat._03), star::cosh(mat._10), star::cosh(mat._11), star::cosh(mat._12), star::cosh(mat._13), star::cosh(mat._20), star::cosh(mat._21), star::cosh(mat._22), star::cosh(mat._23), star::cosh(mat._30), star::cosh(mat._31), star::cosh(mat._32), star::cosh(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> tanh(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::tanh(vec.x), star::tanh(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> tanh(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::tanh(vec.x), star::tanh(vec.y), star::tanh(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> tanh(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::tanh(vec.x), star::tanh(vec.y), star::tanh(vec.z), star::tanh(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> tanh(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::tanh(mat._00), star::tanh(mat._01), star::tanh(mat._10), star::tanh(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> tanh(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::tanh(mat._00), star::tanh(mat._01), star::tanh(mat._02), star::tanh(mat._10), star::tanh(mat._11), star::tanh(mat._12), star::tanh(mat._20), star::tanh(mat._21), star::tanh(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> tanh(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::tanh(mat._00), star::tanh(mat._01), star::tanh(mat._02), star::tanh(mat._03), star::tanh(mat._10), star::tanh(mat._11), star::tanh(mat._12), star::tanh(mat._13), star::tanh(mat._20), star::tanh(mat._21), star::tanh(mat._22), star::tanh(mat._23), star::tanh(mat._30), star::tanh(mat._31), star::tanh(mat._32), star::tanh(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fastSqrt(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fastSqrt(vec.x), star::fastSqrt(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fastSqrt(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fastSqrt(vec.x), star::fastSqrt(vec.y), star::fastSqrt(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fastSqrt(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fastSqrt(vec.x), star::fastSqrt(vec.y), star::fastSqrt(vec.z), star::fastSqrt(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fastSqrt(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fastSqrt(mat._00), star::fastSqrt(mat._01), star::fastSqrt(mat._10), star::fastSqrt(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fastSqrt(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fastSqrt(mat._00), star::fastSqrt(mat._01), star::fastSqrt(mat._02), star::fastSqrt(mat._10), star::fastSqrt(mat._11), star::fastSqrt(mat._12), star::fastSqrt(mat._20), star::fastSqrt(mat._21), star::fastSqrt(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fastSqrt(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fastSqrt(mat._00), star::fastSqrt(mat._01), star::fastSqrt(mat._02), star::fastSqrt(mat._03), star::fastSqrt(mat._10), star::fastSqrt(mat._11), star::fastSqrt(mat._12), star::fastSqrt(mat._13), star::fastSqrt(mat._20), star::fastSqrt(mat._21), star::fastSqrt(mat._22), star::fastSqrt(mat._23), star::fastSqrt(mat._30), star::fastSqrt(mat._31), star::fastSqrt(mat._32), star::fastSqrt(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fastRsqrt(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fastRsqrt(vec.x), star::fastRsqrt(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fastRsqrt(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fastRsqrt(vec.x), star::fastRsqrt(vec.y), star::fastRsqrt(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fastRsqrt(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fastRsqrt(vec.x), star::fastRsqrt(vec.y), star::fastRsqrt(vec.z), star::fastRsqrt(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fastRsqrt(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fastRsqrt(mat._00), star::fastRsqrt(mat._01), star::fastRsqrt(mat._10), star::fastRsqrt(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fastRsqrt(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fastRsqrt(mat._00), star::fastRsqrt(mat._01), star::fastRsqrt(mat._02), star::fastRsqrt(mat._10), star::fastRsqrt(mat._11), star::fastRsqrt(mat._12), star::fastRsqrt(mat._20), star::fastRsqrt(mat._21), star::fastRsqrt(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fastRsqrt(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fastRsqrt(mat._00), star::fastRsqrt(mat._01), star::fastRsqrt(mat._02), star::fastRsqrt(mat._03), star::fastRsqrt(mat._10), star::fastRsqrt(mat._11), star::fastRsqrt(mat._12), star::fastRsqrt(mat._13), star::fastRsqrt(mat._20), star::fastRsqrt(mat._21), star::fastRsqrt(mat._22), star::fastRsqrt(mat._23), star::fastRsqrt(mat._30), star::fastRsqrt(mat._31), star::fastRsqrt(mat._32), star::fastRsqrt(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fastPow(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fastPow(vec.x), star::fastPow(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fastPow(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fastPow(vec.x), star::fastPow(vec.y), star::fastPow(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fastPow(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fastPow(vec.x), star::fastPow(vec.y), star::fastPow(vec.z), star::fastPow(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fastPow(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fastPow(mat._00), star::fastPow(mat._01), star::fastPow(mat._10), star::fastPow(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fastPow(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fastPow(mat._00), star::fastPow(mat._01), star::fastPow(mat._02), star::fastPow(mat._10), star::fastPow(mat._11), star::fastPow(mat._12), star::fastPow(mat._20), star::fastPow(mat._21), star::fastPow(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fastPow(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fastPow(mat._00), star::fastPow(mat._01), star::fastPow(mat._02), star::fastPow(mat._03), star::fastPow(mat._10), star::fastPow(mat._11), star::fastPow(mat._12), star::fastPow(mat._13), star::fastPow(mat._20), star::fastPow(mat._21), star::fastPow(mat._22), star::fastPow(mat._23), star::fastPow(mat._30), star::fastPow(mat._31), star::fastPow(mat._32), star::fastPow(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fastExp(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fastExp(vec.x), star::fastExp(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fastExp(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fastExp(vec.x), star::fastExp(vec.y), star::fastExp(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fastExp(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fastExp(vec.x), star::fastExp(vec.y), star::fastExp(vec.z), star::fastExp(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fastExp(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fastExp(mat._00), star::fastExp(mat._01), star::fastExp(mat._10), star::fastExp(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fastExp(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fastExp(mat._00), star::fastExp(mat._01), star::fastExp(mat._02), star::fastExp(mat._10), star::fastExp(mat._11), star::fastExp(mat._12), star::fastExp(mat._20), star::fastExp(mat._21), star::fastExp(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fastExp(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fastExp(mat._00), star::fastExp(mat._01), star::fastExp(mat._02), star::fastExp(mat._03), star::fastExp(mat._10), star::fastExp(mat._11), star::fastExp(mat._12), star::fastExp(mat._13), star::fastExp(mat._20), star::fastExp(mat._21), star::fastExp(mat._22), star::fastExp(mat._23), star::fastExp(mat._30), star::fastExp(mat._31), star::fastExp(mat._32), star::fastExp(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fastLn(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fastLn(vec.x), star::fastLn(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fastLn(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fastLn(vec.x), star::fastLn(vec.y), star::fastLn(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fastLn(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fastLn(vec.x), star::fastLn(vec.y), star::fastLn(vec.z), star::fastLn(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fastLn(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fastLn(mat._00), star::fastLn(mat._01), star::fastLn(mat._10), star::fastLn(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fastLn(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fastLn(mat._00), star::fastLn(mat._01), star::fastLn(mat._02), star::fastLn(mat._10), star::fastLn(mat._11), star::fastLn(mat._12), star::fastLn(mat._20), star::fastLn(mat._21), star::fastLn(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fastLn(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fastLn(mat._00), star::fastLn(mat._01), star::fastLn(mat._02), star::fastLn(mat._03), star::fastLn(mat._10), star::fastLn(mat._11), star::fastLn(mat._12), star::fastLn(mat._13), star::fastLn(mat._20), star::fastLn(mat._21), star::fastLn(mat._22), star::fastLn(mat._23), star::fastLn(mat._30), star::fastLn(mat._31), star::fastLn(mat._32), star::fastLn(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fastSin(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fastSin(vec.x), star::fastSin(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fastSin(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fastSin(vec.x), star::fastSin(vec.y), star::fastSin(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fastSin(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fastSin(vec.x), star::fastSin(vec.y), star::fastSin(vec.z), star::fastSin(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fastSin(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fastSin(mat._00), star::fastSin(mat._01), star::fastSin(mat._10), star::fastSin(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fastSin(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fastSin(mat._00), star::fastSin(mat._01), star::fastSin(mat._02), star::fastSin(mat._10), star::fastSin(mat._11), star::fastSin(mat._12), star::fastSin(mat._20), star::fastSin(mat._21), star::fastSin(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fastSin(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fastSin(mat._00), star::fastSin(mat._01), star::fastSin(mat._02), star::fastSin(mat._03), star::fastSin(mat._10), star::fastSin(mat._11), star::fastSin(mat._12), star::fastSin(mat._13), star::fastSin(mat._20), star::fastSin(mat._21), star::fastSin(mat._22), star::fastSin(mat._23), star::fastSin(mat._30), star::fastSin(mat._31), star::fastSin(mat._32), star::fastSin(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fastCos(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fastCos(vec.x), star::fastCos(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fastCos(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fastCos(vec.x), star::fastCos(vec.y), star::fastCos(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fastCos(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fastCos(vec.x), star::fastCos(vec.y), star::fastCos(vec.z), star::fastCos(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fastCos(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fastCos(mat._00), star::fastCos(mat._01), star::fastCos(mat._10), star::fastCos(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fastCos(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fastCos(mat._00), star::fastCos(mat._01), star::fastCos(mat._02), star::fastCos(mat._10), star::fastCos(mat._11), star::fastCos(mat._12), star::fastCos(mat._20), star::fastCos(mat._21), star::fastCos(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fastCos(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fastCos(mat._00), star::fastCos(mat._01), star::fastCos(mat._02), star::fastCos(mat._03), star::fastCos(mat._10), star::fastCos(mat._11), star::fastCos(mat._12), star::fastCos(mat._13), star::fastCos(mat._20), star::fastCos(mat._21), star::fastCos(mat._22), star::fastCos(mat._23), star::fastCos(mat._30), star::fastCos(mat._31), star::fastCos(mat._32), star::fastCos(mat._33)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> fastTan(star::vec<T, 2> vec) noexcept { return star::vec<T, 2>(star::fastTan(vec.x), star::fastTan(vec.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> fastTan(star::vec<T, 3> vec) noexcept { return star::vec<T, 3>(star::fastTan(vec.x), star::fastTan(vec.y), star::fastTan(vec.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> fastTan(star::vec<T, 4> vec) noexcept { return star::vec<T, 4>(star::fastTan(vec.x), star::fastTan(vec.y), star::fastTan(vec.z), star::fastTan(vec.w)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> fastTan(const star::mat<T, 2>& mat) noexcept { return star::mat<T, 2>(star::fastTan(mat._00), star::fastTan(mat._01), star::fastTan(mat._10), star::fastTan(mat._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> fastTan(const star::mat<T, 3>& mat) noexcept { return star::mat<T, 3>(star::fastTan(mat._00), star::fastTan(mat._01), star::fastTan(mat._02), star::fastTan(mat._10), star::fastTan(mat._11), star::fastTan(mat._12), star::fastTan(mat._20), star::fastTan(mat._21), star::fastTan(mat._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> fastTan(const star::mat<T, 4>& mat) noexcept { return star::mat<T, 4>(star::fastTan(mat._00), star::fastTan(mat._01), star::fastTan(mat._02), star::fastTan(mat._03), star::fastTan(mat._10), star::fastTan(mat._11), star::fastTan(mat._12), star::fastTan(mat._13), star::fastTan(mat._20), star::fastTan(mat._21), star::fastTan(mat._22), star::fastTan(mat._23), star::fastTan(mat._30), star::fastTan(mat._31), star::fastTan(mat._32), star::fastTan(mat._33)); }

	template<typename T> STAR_FUNCTION star::vec<T, 2> min(star::vec<T, 2> a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::min(a.x, b.x), star::min(a.y, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> min(star::vec<T, 3> a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::min(a.x, b.x), star::min(a.y, b.y), star::min(a.z, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> min(star::vec<T, 4> a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::min(a.x, b.x), star::min(a.y, b.y), star::min(a.z, b.z), star::min(a.w, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> min(T a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::min(a, b.x), star::min(a, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> min(T a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::min(a, b.x), star::min(a, b.y), star::min(a, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> min(T a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::min(a, b.x), star::min(a, b.y), star::min(a, b.z), star::min(a, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> min(star::vec<T, 2> a, T b) noexcept { return star::vec<T, 2>(star::min(a.x, b), star::min(a.y, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> min(star::vec<T, 3> a, T b) noexcept { return star::vec<T, 3>(star::min(a.x, b), star::min(a.y, b), star::min(a.z, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> min(star::vec<T, 4> a, T b) noexcept { return star::vec<T, 4>(star::min(a.x, b), star::min(a.y, b), star::min(a.z, b), star::min(a.w, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> min(const star::mat<T, 2>& a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::min(a._00, b._00), star::min(a._01, b._01), star::min(a._10, b._10), star::min(a._11, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> min(const star::mat<T, 3>& a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::min(a._00, b._00), star::min(a._01, b._01), star::min(a._02, b._02), star::min(a._10, b._10), star::min(a._11, b._11), star::min(a._12, b._12), star::min(a._20, b._20), star::min(a._21, b._21), star::min(a._22, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> min(const star::mat<T, 4>& a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::min(a._00, b._00), star::min(a._01, b._01), star::min(a._02, b._02), star::min(a._03, b._03), star::min(a._10, b._10), star::min(a._11, b._11), star::min(a._12, b._12), star::min(a._13, b._13), star::min(a._20, b._20), star::min(a._21, b._21), star::min(a._22, b._22), star::min(a._23, b._23), star::min(a._30, b._30), star::min(a._31, b._31), star::min(a._32, b._32), star::min(a._33, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> min(T a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::min(a, b._00), star::min(a, b._01), star::min(a, b._10), star::min(a, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> min(T a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::min(a, b._00), star::min(a, b._01), star::min(a, b._02), star::min(a, b._10), star::min(a, b._11), star::min(a, b._12), star::min(a, b._20), star::min(a, b._21), star::min(a, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> min(T a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::min(a, b._00), star::min(a, b._01), star::min(a, b._02), star::min(a, b._03), star::min(a, b._10), star::min(a, b._11), star::min(a, b._12), star::min(a, b._13), star::min(a, b._20), star::min(a, b._21), star::min(a, b._22), star::min(a, b._23), star::min(a, b._30), star::min(a, b._31), star::min(a, b._32), star::min(a, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> min(const star::mat<T, 2>& a, T b) noexcept { return star::mat<T, 2>(star::min(a._00, b), star::min(a._01, b), star::min(a._10, b), star::min(a._11, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> min(const star::mat<T, 3>& a, T b) noexcept { return star::mat<T, 3>(star::min(a._00, b), star::min(a._01, b), star::min(a._02, b), star::min(a._10, b), star::min(a._11, b), star::min(a._12, b), star::min(a._20, b), star::min(a._21, b), star::min(a._22, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> min(const star::mat<T, 4>& a, T b) noexcept { return star::mat<T, 4>(star::min(a._00, b), star::min(a._01, b), star::min(a._02, b), star::min(a._03, b), star::min(a._10, b), star::min(a._11, b), star::min(a._12, b), star::min(a._13, b), star::min(a._20, b), star::min(a._21, b), star::min(a._22, b), star::min(a._23, b), star::min(a._30, b), star::min(a._31, b), star::min(a._32, b), star::min(a._33, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> max(star::vec<T, 2> a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::max(a.x, b.x), star::max(a.y, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> max(star::vec<T, 3> a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::max(a.x, b.x), star::max(a.y, b.y), star::max(a.z, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> max(star::vec<T, 4> a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::max(a.x, b.x), star::max(a.y, b.y), star::max(a.z, b.z), star::max(a.w, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> max(T a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::max(a, b.x), star::max(a, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> max(T a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::max(a, b.x), star::max(a, b.y), star::max(a, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> max(T a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::max(a, b.x), star::max(a, b.y), star::max(a, b.z), star::max(a, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> max(star::vec<T, 2> a, T b) noexcept { return star::vec<T, 2>(star::max(a.x, b), star::max(a.y, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> max(star::vec<T, 3> a, T b) noexcept { return star::vec<T, 3>(star::max(a.x, b), star::max(a.y, b), star::max(a.z, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> max(star::vec<T, 4> a, T b) noexcept { return star::vec<T, 4>(star::max(a.x, b), star::max(a.y, b), star::max(a.z, b), star::max(a.w, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> max(const star::mat<T, 2>& a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::max(a._00, b._00), star::max(a._01, b._01), star::max(a._10, b._10), star::max(a._11, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> max(const star::mat<T, 3>& a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::max(a._00, b._00), star::max(a._01, b._01), star::max(a._02, b._02), star::max(a._10, b._10), star::max(a._11, b._11), star::max(a._12, b._12), star::max(a._20, b._20), star::max(a._21, b._21), star::max(a._22, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> max(const star::mat<T, 4>& a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::max(a._00, b._00), star::max(a._01, b._01), star::max(a._02, b._02), star::max(a._03, b._03), star::max(a._10, b._10), star::max(a._11, b._11), star::max(a._12, b._12), star::max(a._13, b._13), star::max(a._20, b._20), star::max(a._21, b._21), star::max(a._22, b._22), star::max(a._23, b._23), star::max(a._30, b._30), star::max(a._31, b._31), star::max(a._32, b._32), star::max(a._33, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> max(T a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::max(a, b._00), star::max(a, b._01), star::max(a, b._10), star::max(a, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> max(T a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::max(a, b._00), star::max(a, b._01), star::max(a, b._02), star::max(a, b._10), star::max(a, b._11), star::max(a, b._12), star::max(a, b._20), star::max(a, b._21), star::max(a, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> max(T a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::max(a, b._00), star::max(a, b._01), star::max(a, b._02), star::max(a, b._03), star::max(a, b._10), star::max(a, b._11), star::max(a, b._12), star::max(a, b._13), star::max(a, b._20), star::max(a, b._21), star::max(a, b._22), star::max(a, b._23), star::max(a, b._30), star::max(a, b._31), star::max(a, b._32), star::max(a, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> max(const star::mat<T, 2>& a, T b) noexcept { return star::mat<T, 2>(star::max(a._00, b), star::max(a._01, b), star::max(a._10, b), star::max(a._11, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> max(const star::mat<T, 3>& a, T b) noexcept { return star::mat<T, 3>(star::max(a._00, b), star::max(a._01, b), star::max(a._02, b), star::max(a._10, b), star::max(a._11, b), star::max(a._12, b), star::max(a._20, b), star::max(a._21, b), star::max(a._22, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> max(const star::mat<T, 4>& a, T b) noexcept { return star::mat<T, 4>(star::max(a._00, b), star::max(a._01, b), star::max(a._02, b), star::max(a._03, b), star::max(a._10, b), star::max(a._11, b), star::max(a._12, b), star::max(a._13, b), star::max(a._20, b), star::max(a._21, b), star::max(a._22, b), star::max(a._23, b), star::max(a._30, b), star::max(a._31, b), star::max(a._32, b), star::max(a._33, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> mod(star::vec<T, 2> a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::mod(a.x, b.x), star::mod(a.y, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> mod(star::vec<T, 3> a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::mod(a.x, b.x), star::mod(a.y, b.y), star::mod(a.z, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> mod(star::vec<T, 4> a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::mod(a.x, b.x), star::mod(a.y, b.y), star::mod(a.z, b.z), star::mod(a.w, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> mod(T a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::mod(a, b.x), star::mod(a, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> mod(T a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::mod(a, b.x), star::mod(a, b.y), star::mod(a, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> mod(T a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::mod(a, b.x), star::mod(a, b.y), star::mod(a, b.z), star::mod(a, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> mod(star::vec<T, 2> a, T b) noexcept { return star::vec<T, 2>(star::mod(a.x, b), star::mod(a.y, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> mod(star::vec<T, 3> a, T b) noexcept { return star::vec<T, 3>(star::mod(a.x, b), star::mod(a.y, b), star::mod(a.z, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> mod(star::vec<T, 4> a, T b) noexcept { return star::vec<T, 4>(star::mod(a.x, b), star::mod(a.y, b), star::mod(a.z, b), star::mod(a.w, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> mod(const star::mat<T, 2>& a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::mod(a._00, b._00), star::mod(a._01, b._01), star::mod(a._10, b._10), star::mod(a._11, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> mod(const star::mat<T, 3>& a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::mod(a._00, b._00), star::mod(a._01, b._01), star::mod(a._02, b._02), star::mod(a._10, b._10), star::mod(a._11, b._11), star::mod(a._12, b._12), star::mod(a._20, b._20), star::mod(a._21, b._21), star::mod(a._22, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> mod(const star::mat<T, 4>& a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::mod(a._00, b._00), star::mod(a._01, b._01), star::mod(a._02, b._02), star::mod(a._03, b._03), star::mod(a._10, b._10), star::mod(a._11, b._11), star::mod(a._12, b._12), star::mod(a._13, b._13), star::mod(a._20, b._20), star::mod(a._21, b._21), star::mod(a._22, b._22), star::mod(a._23, b._23), star::mod(a._30, b._30), star::mod(a._31, b._31), star::mod(a._32, b._32), star::mod(a._33, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> mod(T a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::mod(a, b._00), star::mod(a, b._01), star::mod(a, b._10), star::mod(a, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> mod(T a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::mod(a, b._00), star::mod(a, b._01), star::mod(a, b._02), star::mod(a, b._10), star::mod(a, b._11), star::mod(a, b._12), star::mod(a, b._20), star::mod(a, b._21), star::mod(a, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> mod(T a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::mod(a, b._00), star::mod(a, b._01), star::mod(a, b._02), star::mod(a, b._03), star::mod(a, b._10), star::mod(a, b._11), star::mod(a, b._12), star::mod(a, b._13), star::mod(a, b._20), star::mod(a, b._21), star::mod(a, b._22), star::mod(a, b._23), star::mod(a, b._30), star::mod(a, b._31), star::mod(a, b._32), star::mod(a, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> mod(const star::mat<T, 2>& a, T b) noexcept { return star::mat<T, 2>(star::mod(a._00, b), star::mod(a._01, b), star::mod(a._10, b), star::mod(a._11, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> mod(const star::mat<T, 3>& a, T b) noexcept { return star::mat<T, 3>(star::mod(a._00, b), star::mod(a._01, b), star::mod(a._02, b), star::mod(a._10, b), star::mod(a._11, b), star::mod(a._12, b), star::mod(a._20, b), star::mod(a._21, b), star::mod(a._22, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> mod(const star::mat<T, 4>& a, T b) noexcept { return star::mat<T, 4>(star::mod(a._00, b), star::mod(a._01, b), star::mod(a._02, b), star::mod(a._03, b), star::mod(a._10, b), star::mod(a._11, b), star::mod(a._12, b), star::mod(a._13, b), star::mod(a._20, b), star::mod(a._21, b), star::mod(a._22, b), star::mod(a._23, b), star::mod(a._30, b), star::mod(a._31, b), star::mod(a._32, b), star::mod(a._33, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> pow(star::vec<T, 2> a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::pow(a.x, b.x), star::pow(a.y, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> pow(star::vec<T, 3> a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::pow(a.x, b.x), star::pow(a.y, b.y), star::pow(a.z, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> pow(star::vec<T, 4> a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::pow(a.x, b.x), star::pow(a.y, b.y), star::pow(a.z, b.z), star::pow(a.w, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> pow(T a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::pow(a, b.x), star::pow(a, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> pow(T a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::pow(a, b.x), star::pow(a, b.y), star::pow(a, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> pow(T a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::pow(a, b.x), star::pow(a, b.y), star::pow(a, b.z), star::pow(a, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> pow(star::vec<T, 2> a, T b) noexcept { return star::vec<T, 2>(star::pow(a.x, b), star::pow(a.y, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> pow(star::vec<T, 3> a, T b) noexcept { return star::vec<T, 3>(star::pow(a.x, b), star::pow(a.y, b), star::pow(a.z, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> pow(star::vec<T, 4> a, T b) noexcept { return star::vec<T, 4>(star::pow(a.x, b), star::pow(a.y, b), star::pow(a.z, b), star::pow(a.w, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> pow(const star::mat<T, 2>& a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::pow(a._00, b._00), star::pow(a._01, b._01), star::pow(a._10, b._10), star::pow(a._11, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> pow(const star::mat<T, 3>& a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::pow(a._00, b._00), star::pow(a._01, b._01), star::pow(a._02, b._02), star::pow(a._10, b._10), star::pow(a._11, b._11), star::pow(a._12, b._12), star::pow(a._20, b._20), star::pow(a._21, b._21), star::pow(a._22, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> pow(const star::mat<T, 4>& a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::pow(a._00, b._00), star::pow(a._01, b._01), star::pow(a._02, b._02), star::pow(a._03, b._03), star::pow(a._10, b._10), star::pow(a._11, b._11), star::pow(a._12, b._12), star::pow(a._13, b._13), star::pow(a._20, b._20), star::pow(a._21, b._21), star::pow(a._22, b._22), star::pow(a._23, b._23), star::pow(a._30, b._30), star::pow(a._31, b._31), star::pow(a._32, b._32), star::pow(a._33, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> pow(T a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::pow(a, b._00), star::pow(a, b._01), star::pow(a, b._10), star::pow(a, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> pow(T a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::pow(a, b._00), star::pow(a, b._01), star::pow(a, b._02), star::pow(a, b._10), star::pow(a, b._11), star::pow(a, b._12), star::pow(a, b._20), star::pow(a, b._21), star::pow(a, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> pow(T a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::pow(a, b._00), star::pow(a, b._01), star::pow(a, b._02), star::pow(a, b._03), star::pow(a, b._10), star::pow(a, b._11), star::pow(a, b._12), star::pow(a, b._13), star::pow(a, b._20), star::pow(a, b._21), star::pow(a, b._22), star::pow(a, b._23), star::pow(a, b._30), star::pow(a, b._31), star::pow(a, b._32), star::pow(a, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> pow(const star::mat<T, 2>& a, T b) noexcept { return star::mat<T, 2>(star::pow(a._00, b), star::pow(a._01, b), star::pow(a._10, b), star::pow(a._11, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> pow(const star::mat<T, 3>& a, T b) noexcept { return star::mat<T, 3>(star::pow(a._00, b), star::pow(a._01, b), star::pow(a._02, b), star::pow(a._10, b), star::pow(a._11, b), star::pow(a._12, b), star::pow(a._20, b), star::pow(a._21, b), star::pow(a._22, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> pow(const star::mat<T, 4>& a, T b) noexcept { return star::mat<T, 4>(star::pow(a._00, b), star::pow(a._01, b), star::pow(a._02, b), star::pow(a._03, b), star::pow(a._10, b), star::pow(a._11, b), star::pow(a._12, b), star::pow(a._13, b), star::pow(a._20, b), star::pow(a._21, b), star::pow(a._22, b), star::pow(a._23, b), star::pow(a._30, b), star::pow(a._31, b), star::pow(a._32, b), star::pow(a._33, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> atan(star::vec<T, 2> a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::atan(a.x, b.x), star::atan(a.y, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> atan(star::vec<T, 3> a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::atan(a.x, b.x), star::atan(a.y, b.y), star::atan(a.z, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> atan(star::vec<T, 4> a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::atan(a.x, b.x), star::atan(a.y, b.y), star::atan(a.z, b.z), star::atan(a.w, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> atan(T a, star::vec<T, 2> b) noexcept { return star::vec<T, 2>(star::atan(a, b.x), star::atan(a, b.y)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> atan(T a, star::vec<T, 3> b) noexcept { return star::vec<T, 3>(star::atan(a, b.x), star::atan(a, b.y), star::atan(a, b.z)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> atan(T a, star::vec<T, 4> b) noexcept { return star::vec<T, 4>(star::atan(a, b.x), star::atan(a, b.y), star::atan(a, b.z), star::atan(a, b.w)); }
	template<typename T> STAR_FUNCTION star::vec<T, 2> atan(star::vec<T, 2> a, T b) noexcept { return star::vec<T, 2>(star::atan(a.x, b), star::atan(a.y, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 3> atan(star::vec<T, 3> a, T b) noexcept { return star::vec<T, 3>(star::atan(a.x, b), star::atan(a.y, b), star::atan(a.z, b)); }
	template<typename T> STAR_FUNCTION star::vec<T, 4> atan(star::vec<T, 4> a, T b) noexcept { return star::vec<T, 4>(star::atan(a.x, b), star::atan(a.y, b), star::atan(a.z, b), star::atan(a.w, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> atan(const star::mat<T, 2>& a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::atan(a._00, b._00), star::atan(a._01, b._01), star::atan(a._10, b._10), star::atan(a._11, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> atan(const star::mat<T, 3>& a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::atan(a._00, b._00), star::atan(a._01, b._01), star::atan(a._02, b._02), star::atan(a._10, b._10), star::atan(a._11, b._11), star::atan(a._12, b._12), star::atan(a._20, b._20), star::atan(a._21, b._21), star::atan(a._22, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> atan(const star::mat<T, 4>& a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::atan(a._00, b._00), star::atan(a._01, b._01), star::atan(a._02, b._02), star::atan(a._03, b._03), star::atan(a._10, b._10), star::atan(a._11, b._11), star::atan(a._12, b._12), star::atan(a._13, b._13), star::atan(a._20, b._20), star::atan(a._21, b._21), star::atan(a._22, b._22), star::atan(a._23, b._23), star::atan(a._30, b._30), star::atan(a._31, b._31), star::atan(a._32, b._32), star::atan(a._33, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> atan(T a, const star::mat<T, 2>& b) noexcept { return star::mat<T, 2>(star::atan(a, b._00), star::atan(a, b._01), star::atan(a, b._10), star::atan(a, b._11)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> atan(T a, const star::mat<T, 3>& b) noexcept { return star::mat<T, 3>(star::atan(a, b._00), star::atan(a, b._01), star::atan(a, b._02), star::atan(a, b._10), star::atan(a, b._11), star::atan(a, b._12), star::atan(a, b._20), star::atan(a, b._21), star::atan(a, b._22)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> atan(T a, const star::mat<T, 4>& b) noexcept { return star::mat<T, 4>(star::atan(a, b._00), star::atan(a, b._01), star::atan(a, b._02), star::atan(a, b._03), star::atan(a, b._10), star::atan(a, b._11), star::atan(a, b._12), star::atan(a, b._13), star::atan(a, b._20), star::atan(a, b._21), star::atan(a, b._22), star::atan(a, b._23), star::atan(a, b._30), star::atan(a, b._31), star::atan(a, b._32), star::atan(a, b._33)); }
	template<typename T> STAR_FUNCTION star::mat<T, 2> atan(const star::mat<T, 2>& a, T b) noexcept { return star::mat<T, 2>(star::atan(a._00, b), star::atan(a._01, b), star::atan(a._10, b), star::atan(a._11, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 3> atan(const star::mat<T, 3>& a, T b) noexcept { return star::mat<T, 3>(star::atan(a._00, b), star::atan(a._01, b), star::atan(a._02, b), star::atan(a._10, b), star::atan(a._11, b), star::atan(a._12, b), star::atan(a._20, b), star::atan(a._21, b), star::atan(a._22, b)); }
	template<typename T> STAR_FUNCTION star::mat<T, 4> atan(const star::mat<T, 4>& a, T b) noexcept { return star::mat<T, 4>(star::atan(a._00, b), star::atan(a._01, b), star::atan(a._02, b), star::atan(a._03, b), star::atan(a._10, b), star::atan(a._11, b), star::atan(a._12, b), star::atan(a._13, b), star::atan(a._20, b), star::atan(a._21, b), star::atan(a._22, b), star::atan(a._23, b), star::atan(a._30, b), star::atan(a._31, b), star::atan(a._32, b), star::atan(a._33, b)); }

	template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> clamp(star::vec<T, 2> a, star::vec<T, 2> b, star::vec<T, 2> c) noexcept { return star::vec<T, 2>(star::clamp(a.x, b.x, c.x), star::clamp(a.y, b.y, c.y)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> clamp(star::vec<T, 3> a, star::vec<T, 3> b, star::vec<T, 3> c) noexcept { return star::vec<T, 3>(star::clamp(a.x, b.x, c.x), star::clamp(a.y, b.y, c.y), star::clamp(a.z, b.z, c.z)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> clamp(star::vec<T, 4> a, star::vec<T, 4> b, star::vec<T, 4> c) noexcept { return star::vec<T, 4>(star::clamp(a.x, b.x, c.x), star::clamp(a.y, b.y, c.y), star::clamp(a.z, b.z, c.z), star::clamp(a.w, b.w, c.w)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 2> clamp(star::vec<T, 2> a, T b, T c) noexcept { return star::vec<T, 2>(star::clamp(a.x, b, c), star::clamp(a.y, b, c)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 3> clamp(star::vec<T, 3> a, T b, T c) noexcept { return star::vec<T, 3>(star::clamp(a.x, b, c), star::clamp(a.y, b, c), star::clamp(a.z, b, c)); }
	template<typename T> STAR_FUNCTION constexpr star::vec<T, 4> clamp(star::vec<T, 4> a, T b, T c) noexcept { return star::vec<T, 4>(star::clamp(a.x, b, c), star::clamp(a.y, b, c), star::clamp(a.z, b, c), star::clamp(a.w, b, c)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> clamp(const star::mat<T, 2>& a, const star::mat<T, 2>& b, const star::mat<T, 2>& c) noexcept { return star::mat<T, 2>(star::clamp(a._00, b._00, c._00), star::clamp(a._01, b._01, c._01), star::clamp(a._10, b._10, c._10), star::clamp(a._11, b._11, c._11)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> clamp(const star::mat<T, 3>& a, const star::mat<T, 3>& b, const star::mat<T, 3>& c) noexcept { return star::mat<T, 3>(star::clamp(a._00, b._00, c._00), star::clamp(a._01, b._01, c._01), star::clamp(a._02, b._02, c._02), star::clamp(a._10, b._10, c._10), star::clamp(a._11, b._11, c._11), star::clamp(a._12, b._12, c._12), star::clamp(a._20, b._20, c._20), star::clamp(a._21, b._21, c._21), star::clamp(a._22, b._22, c._22)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> clamp(const star::mat<T, 4>& a, const star::mat<T, 4>& b, const star::mat<T, 4>& c) noexcept { return star::mat<T, 4>(star::clamp(a._00, b._00, c._00), star::clamp(a._01, b._01, c._01), star::clamp(a._02, b._02, c._02), star::clamp(a._03, b._03, c._03), star::clamp(a._10, b._10, c._10), star::clamp(a._11, b._11, c._11), star::clamp(a._12, b._12, c._12), star::clamp(a._13, b._13, c._13), star::clamp(a._20, b._20, c._20), star::clamp(a._21, b._21, c._21), star::clamp(a._22, b._22, c._22), star::clamp(a._23, b._23, c._23), star::clamp(a._30, b._30, c._30), star::clamp(a._31, b._31, c._31), star::clamp(a._32, b._32, c._32), star::clamp(a._33, b._33, c._33)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 2> clamp(T a, T b, T c) noexcept { return star::mat<T, 2>(star::clamp(a._00, b, c), star::clamp(a._01, b, c), star::clamp(a._10, b, c), star::clamp(a._11, b, c)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 3> clamp(T a, T b, T c) noexcept { return star::mat<T, 3>(star::clamp(a._00, b, c), star::clamp(a._01, b, c), star::clamp(a._02, b, c), star::clamp(a._10, b, c), star::clamp(a._11, b, c), star::clamp(a._12, b, c), star::clamp(a._20, b, c), star::clamp(a._21, b, c), star::clamp(a._22, b, c)); }
	template<typename T> STAR_FUNCTION constexpr star::mat<T, 4> clamp(T a, T b, T c) noexcept { return star::mat<T, 4>(star::clamp(a._00, b, c), star::clamp(a._01, b, c), star::clamp(a._02, b, c), star::clamp(a._03, b, c), star::clamp(a._10, b, c), star::clamp(a._11, b, c), star::clamp(a._12, b, c), star::clamp(a._13, b, c), star::clamp(a._20, b, c), star::clamp(a._21, b, c), star::clamp(a._22, b, c), star::clamp(a._23, b, c), star::clamp(a._30, b, c), star::clamp(a._31, b, c), star::clamp(a._32, b, c), star::clamp(a._33, b, c)); }

	STAR_FUNCTION bool badFloat(star::vec2 vec) noexcept { return star::badFloat(vec.x) || star::badFloat(vec.y); }
	STAR_FUNCTION bool badFloat(star::vec3 vec) noexcept { return star::badFloat(vec.x) || star::badFloat(vec.y) || star::badFloat(vec.z); }
	STAR_FUNCTION bool badFloat(star::vec4 vec) noexcept { return star::badFloat(vec.x) || star::badFloat(vec.y) || star::badFloat(vec.z) || star::badFloat(vec.w); }
	STAR_FUNCTION bool badFloat(const star::mat2& mat) noexcept { return star::badFloat(mat._00) || star::badFloat(mat._01) || star::badFloat(mat._10) || star::badFloat(mat._11); }
	STAR_FUNCTION bool badFloat(const star::mat3& mat) noexcept { return star::badFloat(mat._00) || star::badFloat(mat._01) || star::badFloat(mat._02) || star::badFloat(mat._10) || star::badFloat(mat._11) || star::badFloat(mat._12) || star::badFloat(mat._20) || star::badFloat(mat._21) || star::badFloat(mat._22); }
	STAR_FUNCTION bool badFloat(const star::mat4& mat) noexcept { return star::badFloat(mat._00) || star::badFloat(mat._01) || star::badFloat(mat._02) || star::badFloat(mat._03) || star::badFloat(mat._10) || star::badFloat(mat._11) || star::badFloat(mat._12) || star::badFloat(mat._13) || star::badFloat(mat._20) || star::badFloat(mat._21) || star::badFloat(mat._22) || star::badFloat(mat._23) || star::badFloat(mat._30) || star::badFloat(mat._31) || star::badFloat(mat._32) || star::badFloat(mat._33); }

}
