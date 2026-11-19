#pragma once
#include <cmath>
#include <cstdint>

#ifndef FRACTAL_KIND
#error FRACTAL_KIND must select a fractal implementation.
#endif

namespace fractal
{
	// Shared canvas and trajectory sizing used by the CPU and CUDA fractal viewers.
	constexpr int canvasWidth = 960;
	constexpr int canvasHeight = 640;
	constexpr unsigned int canvasPointCount = canvasWidth * canvasHeight;
	constexpr unsigned int trajectoryCount = 512;
	constexpr unsigned int stepsPerTrajectoryBatch = 64;
	constexpr unsigned int geometryPointCount = trajectoryCount * stepsPerTrajectoryBatch * 12;
	constexpr unsigned int dragonPointCount = geometryPointCount * 16;
	constexpr unsigned int kochDepth = 5;
	constexpr unsigned int kochSegmentsPerSide = 1024;
	constexpr unsigned int kochSamplesPerSegment = 8;
	constexpr unsigned int kochPointCount = 3 * kochSegmentsPerSide * kochSamplesPerSegment;
	constexpr unsigned int treeDepth = 10;
	constexpr unsigned int treeSegments = (1u << treeDepth) - 1u;
	constexpr unsigned int treeSamplesPerSegment = 24;
	constexpr unsigned int treePointCount = treeSegments * treeSamplesPerSegment;

	// Select storage for Koch Snowflake (6), Fractal Tree (7), pixel fractals (1-3, 8), or trajectories (4, 5, 9).
#if FRACTAL_KIND == 6
	constexpr unsigned int pointCount = kochPointCount;
#elif FRACTAL_KIND == 7
	constexpr unsigned int pointCount = treePointCount;
#elif FRACTAL_KIND == 5
	constexpr unsigned int pointCount = dragonPointCount;
#elif FRACTAL_KIND <= 3 || FRACTAL_KIND == 8
	constexpr unsigned int pointCount = canvasPointCount;
#else
	constexpr unsigned int pointCount = geometryPointCount;
#endif

#if defined(__CUDACC__)
#define FRACTAL_HD __host__ __device__
#else
#define FRACTAL_HD
#endif

	struct Point
	{
		float x;
		float y;
		uint32_t color;
	};

	struct State
	{
		float x;
		float y;
		uint32_t random;
	};

	// Shared xorshift generator used by Barnsley Fern (4), Dragon Curve (5), and Sierpinski Triangle (9).
	FRACTAL_HD inline uint32_t NextRandom(uint32_t& value)
	{
		value ^= value << 13;
		value ^= value >> 17;
		value ^= value << 5;
		return value;
	}

	// Iteration coloring shared by Mandelbrot, Julia, Newton, and 3D Mandelbulb (kinds 1-3, 8).
	FRACTAL_HD inline uint32_t Palette(uint32_t iteration, uint32_t maximum)
	{
		if (iteration >= maximum)
		{
			return 0x00000000u;
		}
		const uint32_t shade = 48u + (iteration * 207u) / maximum;
		if (FRACTAL_KIND == 3)
		{
			return (shade << 16) | ((shade * 3u / 4u) << 8) | (shade / 3u);
		}
		return ((shade / 3u) << 16) | ((shade * 3u / 4u) << 8) | (shade / 2u);
	}

#if FRACTAL_KIND == 8
	FRACTAL_HD inline float MandelbulbDistance(float x, float y, float z)
	{
		float zx = x;
		float zy = y;
		float zz = z;
		float derivative = 1.0f;
		float radius = sqrtf(zx * zx + zy * zy + zz * zz);

		for (unsigned int iteration = 0; iteration < 10u && radius < 2.5f; ++iteration)
		{
			derivative = 8.0f * powf(radius, 7.0f) * derivative + 1.0f;
			radius = sqrtf(zx * zx + zy * zy + zz * zz);
			const float safeRadius = radius < 1.0e-6f ? 1.0e-6f : radius;
			const float theta = acosf(zz / safeRadius);
			const float phi = atan2f(zy, zx);
			const float radiusPower = powf(radius, 8.0f);
			const float sinTheta = sinf(theta * 8.0f);
			zx = radiusPower * sinTheta * cosf(phi * 8.0f) + x;
			zy = radiusPower * sinTheta * sinf(phi * 8.0f) + y;
			zz = radiusPower * cosf(theta * 8.0f) + z;
			radius = sqrtf(zx * zx + zy * zy + zz * zz);
		}
		return 0.5f * logf(radius) * radius / derivative;
	}
#endif

	// Koch Snowflake point generation (kind 6), shared by its CPU and CUDA projects.
	#if FRACTAL_KIND == 6
	FRACTAL_HD inline Point ComputeKochPoint(unsigned int index)
	{
		constexpr float sqrtThreeOverTwo = 0.8660254037844386f;
		constexpr float minimumY = -sqrtThreeOverTwo / 3.0f;
		constexpr float maximumY = sqrtThreeOverTwo;
		constexpr float margin = 24.0f;
		const float availableWidth = canvasWidth - 2.0f * margin;
		const float availableHeight = canvasHeight - 2.0f * margin;
		const float heightScale = availableHeight / (maximumY - minimumY);
		const float scale = availableWidth < heightScale ? availableWidth : heightScale;
		const float centerX = canvasWidth / 2.0f;

		const unsigned int segmentIndex = index / kochSamplesPerSegment;
		const unsigned int side = segmentIndex / kochSegmentsPerSide;
		unsigned int childPath = segmentIndex % kochSegmentsPerSide;
		float startX;
		float startY;
		float vectorX;
		float vectorY;
		if (side == 0)
		{
			startX = -0.5f;
			startY = 0.0f;
			vectorX = 1.0f;
			vectorY = 0.0f;
		}
		else if (side == 1)
		{
			startX = 0.5f;
			startY = 0.0f;
			vectorX = -0.5f;
			vectorY = sqrtThreeOverTwo;
		}
		else
		{
			startX = 0.0f;
			startY = sqrtThreeOverTwo;
			vectorX = -0.5f;
			vectorY = -sqrtThreeOverTwo;
		}

		for (unsigned int level = 0; level < kochDepth; ++level)
		{
			const unsigned int divisor = 1u << (2u * (kochDepth - level - 1u));
			const unsigned int child = childPath / divisor;
			childPath %= divisor;
			const float thirdX = vectorX / 3.0f;
			const float thirdY = vectorY / 3.0f;
			const float peakFirstX = thirdX * 0.5f + thirdY * sqrtThreeOverTwo;
			const float peakFirstY = -thirdX * sqrtThreeOverTwo + thirdY * 0.5f;
			const float peakSecondX = thirdX * 0.5f - thirdY * sqrtThreeOverTwo;
			const float peakSecondY = thirdX * sqrtThreeOverTwo + thirdY * 0.5f;

			if (child == 0)
			{
				vectorX = thirdX;
				vectorY = thirdY;
			}
			else if (child == 1)
			{
				startX += thirdX;
				startY += thirdY;
				vectorX = peakFirstX;
				vectorY = peakFirstY;
			}
			else if (child == 2)
			{
				startX += thirdX + peakFirstX;
				startY += thirdY + peakFirstY;
				vectorX = peakSecondX;
				vectorY = peakSecondY;
			}
			else
			{
				startX += 2.0f * thirdX;
				startY += 2.0f * thirdY;
				vectorX = thirdX;
				vectorY = thirdY;
			}
		}

		const float sample = static_cast<float>(index % kochSamplesPerSegment) / kochSamplesPerSegment;
		const float x = centerX + (startX + vectorX * sample) * scale;
		const float y = margin + (maximumY - (startY + vectorY * sample)) * scale;
		return { x, y, 0x00C86E1Eu };
	}
// Fractal Tree point generation (kind 7), shared by its CPU and CUDA projects.
#elif FRACTAL_KIND == 7
	FRACTAL_HD inline Point ComputeTreePoint(unsigned int index)
	{
		constexpr float branchAngle = 0.436332313f;
		constexpr float lengthRatio = 0.72f;
		constexpr float rootLength = 165.0f;
		const unsigned int segmentIndex = index / treeSamplesPerSegment;
		const unsigned int segmentCode = segmentIndex + 1u;
		unsigned int depth = 0;
		for (unsigned int code = segmentCode; code > 1u; code >>= 1u)
		{
			++depth;
		}

		float startX = canvasWidth / 2.0f;
		float startY = canvasHeight - 28.0f;
		float angle = 0.0f;
		float segmentLength = rootLength;
		for (unsigned int level = 0; level < depth; ++level)
		{
			startX += sinf(angle) * segmentLength;
			startY -= cosf(angle) * segmentLength;
			segmentLength *= lengthRatio;
			const unsigned int direction = (segmentCode >> (depth - level - 1u)) & 1u;
			angle += direction ? branchAngle : -branchAngle;
		}

		const float endX = startX + sinf(angle) * segmentLength;
		const float endY = startY - cosf(angle) * segmentLength;
		const float fraction = static_cast<float>(index % treeSamplesPerSegment) / treeSamplesPerSegment;
		const uint32_t color = depth == 0 ? 0x00805030u : (depth == treeDepth - 1 ? 0x00308020u : 0x00208020u);
		return { startX + (endX - startX) * fraction, startY + (endY - startY) * fraction, color };
	}
// Pixel iteration for Mandelbrot (1), Julia (2), Newton (3), and 3D Mandelbulb (8).
#elif FRACTAL_KIND <= 3 || FRACTAL_KIND == 8
	FRACTAL_HD inline Point ComputePixel(unsigned int index)
	{
		const int px = static_cast<int>(index % canvasWidth);
		const int py = static_cast<int>(index / canvasWidth);
#if FRACTAL_KIND <= 3
#if FRACTAL_KIND == 2 || FRACTAL_KIND == 3
		constexpr float marginFraction = 0.20f;
		constexpr float viewScale = 1.0f / (1.0f - 2.0f * marginFraction);
#else
		constexpr float viewScale = 1.0f;
#endif
		const float u = (static_cast<float>(px) / canvasWidth - 0.5f) * 3.2f * viewScale;
		const float v = (0.5f - static_cast<float>(py) / canvasHeight) * 2.2f * viewScale;
#endif
		uint32_t iteration = 0;
		constexpr uint32_t maximum = FRACTAL_KIND == 8 ? 24u : 180u;

#if FRACTAL_KIND == 1 // Mandelbrot Set
		float x = 0.0f;
		float y = 0.0f;
		for (; iteration < maximum && x * x + y * y <= 256.0f; ++iteration)
		{
			const float nextX = x * x - y * y + u - 0.55f;
			y = 2.0f * x * y + v;
			x = nextX;
		}
#elif FRACTAL_KIND == 2 // Julia Set
		float x = u - 0.2f;
		float y = v;
		for (; iteration < maximum && x * x + y * y <= 256.0f; ++iteration)
		{
			const float nextX = x * x - y * y - 0.745f;
			y = 2.0f * x * y + 0.186f;
			x = nextX;
		}
#elif FRACTAL_KIND == 3 // Newton Fractal
		float x = u * 0.8f;
		float y = v * 0.8f;
		for (; iteration < maximum; ++iteration)
		{
			const float x2 = x * x;
			const float y2 = y * y;
			const float denominator = 3.0f * (x2 + y2) * (x2 + y2);
			if (denominator < 1.0e-12f)
			{
				iteration = maximum;
				break;
			}
			const float z3x = x * (x2 - 3.0f * y2) - 1.0f;
			const float z3y = y * (3.0f * x2 - y2);
			const float deltaX = (z3x * x + z3y * y) / denominator;
			const float deltaY = (z3y * x - z3x * y) / denominator;
			x -= deltaX;
			y -= deltaY;
			if (deltaX * deltaX + deltaY * deltaY < 1.0e-8f)
			{
				break;
			}
		}
#elif FRACTAL_KIND == 8 // 3D Mandelbulb
		const float aspect = static_cast<float>(canvasWidth) / canvasHeight;
		const float rayX = ((static_cast<float>(px) / canvasWidth) * 2.0f - 1.0f) * aspect;
		const float rayY = 1.0f - (static_cast<float>(py) / canvasHeight) * 2.0f;
		float directionX = rayX;
		float directionY = rayY;
		float directionZ = -2.25f;
		const float directionLength = sqrtf(directionX * directionX + directionY * directionY + directionZ * directionZ);
		directionX /= directionLength;
		directionY /= directionLength;
		directionZ /= directionLength;

		const float originX = 0.0f;
		const float originY = 0.0f;
		const float originZ = 3.2f;
		float distance = 0.0f;
		bool hit = false;
		for (unsigned int step = 0; step < 72u; ++step)
		{
			const float pxPosition = originX + directionX * distance;
			const float pyPosition = originY + directionY * distance;
			const float pzPosition = originZ + directionZ * distance;
			const float sceneDistance = MandelbulbDistance(pxPosition, pyPosition, pzPosition);
			if (sceneDistance < 0.0008f)
			{
				hit = true;
				break;
			}
			distance += sceneDistance * 0.7f;
			if (distance > 6.0f)
			{
				break;
			}
		}

		if (hit)
		{
			const float pxPosition = originX + directionX * distance;
			const float pyPosition = originY + directionY * distance;
			const float pzPosition = originZ + directionZ * distance;
			const float epsilon = 0.0015f;
			const float normalX = MandelbulbDistance(pxPosition + epsilon, pyPosition, pzPosition) - MandelbulbDistance(pxPosition - epsilon, pyPosition, pzPosition);
			const float normalY = MandelbulbDistance(pxPosition, pyPosition + epsilon, pzPosition) - MandelbulbDistance(pxPosition, pyPosition - epsilon, pzPosition);
			const float normalZ = MandelbulbDistance(pxPosition, pyPosition, pzPosition + epsilon) - MandelbulbDistance(pxPosition, pyPosition, pzPosition - epsilon);
			const float normalLength = sqrtf(normalX * normalX + normalY * normalY + normalZ * normalZ);
			const float nx = normalX / normalLength;
			const float ny = normalY / normalLength;
			const float nz = normalZ / normalLength;
			const float light = (nx * -0.5f + ny * 0.75f + nz * -0.45f) * 0.5f + 0.5f;
			const uint32_t red = static_cast<uint32_t>(120.0f + light * 135.0f);
			const uint32_t green = static_cast<uint32_t>(55.0f + light * 95.0f);
			const uint32_t blue = static_cast<uint32_t>(30.0f + light * 55.0f);
			return { static_cast<float>(px), static_cast<float>(py), (red << 16) | (green << 8) | blue };
		}
		iteration = 0;
#endif

		const uint32_t color = FRACTAL_KIND == 8 ? 0x000D1B2Au : Palette(iteration, maximum);
		return { static_cast<float>(px), static_cast<float>(py), color };
	}
#endif

// Barnsley Fern point generation (kind 4), shared by its CPU and CUDA projects.
#if FRACTAL_KIND == 4
	FRACTAL_HD inline Point AdvanceState(State& state)
	{
		const uint32_t choice = NextRandom(state.random) % 100u;
		const float x = state.x;
		const float y = state.y;
		if (choice == 0)
		{
			state.x = 0.0f;
			state.y = 0.16f * y;
		}
		else if (choice < 86)
		{
			state.x = 0.85f * x + 0.04f * y;
			state.y = -0.04f * x + 0.85f * y + 1.6f;
		}
		else if (choice < 93)
		{
			state.x = 0.2f * x - 0.26f * y;
			state.y = 0.23f * x + 0.22f * y + 1.6f;
		}
		else
		{
			state.x = -0.15f * x + 0.28f * y;
			state.y = 0.26f * x + 0.24f * y + 0.44f;
		}

		constexpr float minX = -2.1820f;
		constexpr float maxX = 2.6558f;
		constexpr float maxY = 9.9983f;
		constexpr float margin = 24.0f;
		const float availableWidth = canvasWidth - 2.0f * margin;
		const float availableHeight = canvasHeight - 2.0f * margin;
		const float widthScale = availableWidth / (maxX - minX);
		const float heightScale = availableHeight / maxY;
		const float scale = widthScale < heightScale ? widthScale : heightScale;
		const float fernWidth = (maxX - minX) * scale;
		const float offsetX = (canvasWidth - fernWidth) / 2.0f;
		const float offsetY = canvasHeight - margin;
		return { offsetX + (state.x - minX) * scale, offsetY - state.y * scale, 0x00377D14u };
	}
// Dragon Curve trajectory generation (kind 5), shared by its CPU and CUDA projects.
#elif FRACTAL_KIND == 5
	FRACTAL_HD inline Point AdvanceState(State& state)
	{
		const float x = state.x;
		const float y = state.y;
		if (NextRandom(state.random) & 1u)
		{
			state.x = 0.5f * (x - y);
			state.y = 0.5f * (x + y);
		}
		else
		{
			state.x = 1.0f - 0.5f * (x + y);
			state.y = 0.5f * (x - y);
		}

		constexpr float minX = -0.3333248f;
		constexpr float maxX = 1.1666060f;
		constexpr float minY = -0.3333312f;
		constexpr float maxY = 0.6666625f;
		constexpr float marginFraction = 0.20f;
		const float availableWidth = canvasWidth * (1.0f - 2.0f * marginFraction);
		const float availableHeight = canvasHeight * (1.0f - 2.0f * marginFraction);
		const float scale = availableWidth / (maxX - minX) < availableHeight / (maxY - minY)
			? availableWidth / (maxX - minX)
			: availableHeight / (maxY - minY);
		const float dragonWidth = (maxX - minX) * scale;
		const float dragonHeight = (maxY - minY) * scale;
		const float offsetX = (canvasWidth - dragonWidth) * 0.5f;
		const float offsetY = (canvasHeight - dragonHeight) * 0.5f;
		return { offsetX + (state.x - minX) * scale,
				 offsetY + (maxY - state.y) * scale, 0x00B06020u };
	}
// Sierpinski Triangle chaos-game point generation (kind 9), shared by its CPU and CUDA viewers.
#elif FRACTAL_KIND == 9
	FRACTAL_HD inline Point AdvanceState(State& state)
	{
		const unsigned int vertex = NextRandom(state.random) % 3u;
		const float targetX = vertex == 0 ? 0.5f : (vertex == 1 ? 0.0f : 1.0f);
		const float targetY = vertex == 0 ? 0.0f : 1.0f;
		state.x = (state.x + targetX) * 0.5f;
		state.y = (state.y + targetY) * 0.5f;

		constexpr float sqrtThreeOverTwo = 0.8660254037844386f;
		constexpr float margin = 24.0f;
		const float availableWidth = canvasWidth - 2.0f * margin;
		const float availableHeight = canvasHeight - 2.0f * margin;
		const float heightLimitedWidth = availableHeight / sqrtThreeOverTwo;
		const float triangleWidth = availableWidth < heightLimitedWidth ? availableWidth : heightLimitedWidth;
		const float triangleHeight = triangleWidth * sqrtThreeOverTwo;
		const float offsetX = (canvasWidth - triangleWidth) / 2.0f;
		const float offsetY = (canvasHeight - triangleHeight) / 2.0f;
		return { offsetX + state.x * triangleWidth, offsetY + state.y * triangleHeight, 0x00416419u };
	}
#endif

#undef FRACTAL_HD
}
