#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include "FractalAlgorithms.h"

#if FRACTAL_KIND == 1
#define WINDOW_TITLE L"CUDA Mandelbrot Set"
#elif FRACTAL_KIND == 2
#define WINDOW_TITLE L"CUDA Julia Set"
#elif FRACTAL_KIND == 3
#define WINDOW_TITLE L"CUDA Newton Fractal"
#elif FRACTAL_KIND == 4
#define WINDOW_TITLE L"CUDA Barnsley Fern"
#elif FRACTAL_KIND == 5
#define WINDOW_TITLE L"CUDA Dragon Curve"
#elif FRACTAL_KIND == 6
#define WINDOW_TITLE L"CUDA Koch Snowflake"
#elif FRACTAL_KIND == 7
#define WINDOW_TITLE L"CUDA Fractal Tree"
#elif FRACTAL_KIND == 8
#define WINDOW_TITLE L"CUDA 3D Mandelbulb"
#elif FRACTAL_KIND == 9
#define WINDOW_TITLE L"CUDA Sierpinski Triangle"
#endif

namespace
{
	constexpr UINT_PTR animationTimer = 1;
#if FRACTAL_KIND == 6 || FRACTAL_KIND == 7
	constexpr unsigned int batchSize = 1024;
#elif FRACTAL_KIND <= 3 || FRACTAL_KIND == 8
	constexpr unsigned int batchSize = 4096;
#else
	constexpr unsigned int batchSize = fractal::trajectoryCount * fractal::stepsPerTrajectoryBatch;
#endif

	fractal::Point* managedPoints = nullptr;
	fractal::State* managedTrajectories = nullptr;
	std::vector<uint32_t> canvas(fractal::canvasPointCount, 0x00FFFFFFu);
	unsigned int generatedPoints = 0;
	int cudaDevice = 0;
	HWND mainWindow = nullptr;

	#if FRACTAL_KIND == 6 || FRACTAL_KIND == 7 || FRACTAL_KIND <= 3 || FRACTAL_KIND == 8
	__global__ void GeneratePixelBatch(fractal::Point* points, unsigned int firstPoint, unsigned int count)
	{
		const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
		if (index < count)
		{
#if FRACTAL_KIND == 6
			points[firstPoint + index] = fractal::ComputeKochPoint(firstPoint + index);
#elif FRACTAL_KIND == 7
			points[firstPoint + index] = fractal::ComputeTreePoint(firstPoint + index);
#else
			points[firstPoint + index] = fractal::ComputePixel(firstPoint + index);
#endif
		}
	}
#else
	__global__ void GenerateGeometryBatch(fractal::Point* points, fractal::State* states, unsigned int firstPoint)
	{
		const unsigned int lane = blockIdx.x * blockDim.x + threadIdx.x;
		if (lane >= fractal::trajectoryCount)
		{
			return;
		}

		fractal::State state = states[lane];
		for (unsigned int step = 0; step < fractal::stepsPerTrajectoryBatch; ++step)
		{
			const unsigned int outputIndex = firstPoint + step * fractal::trajectoryCount + lane;
			points[outputIndex] = fractal::AdvanceState(state);
		}
		states[lane] = state;
	}
#endif

	bool CheckCuda(cudaError_t result, const wchar_t* operation)
	{
		if (result == cudaSuccess)
		{
			return true;
		}
		wchar_t message[512];
		swprintf_s(message, L"%ls failed: %hs", operation, cudaGetErrorString(result));
		MessageBoxW(mainWindow, message, WINDOW_TITLE, MB_OK | MB_ICONERROR);
		return false;
	}

	void StopAnimation()
	{
		if (mainWindow)
		{
			KillTimer(mainWindow, animationTimer);
		}
	}

	void ReleaseCudaMemory()
	{
		if (managedTrajectories)
		{
			CheckCuda(cudaFree(managedTrajectories), L"Freeing unified trajectory memory");
			managedTrajectories = nullptr;
		}
		if (managedPoints)
		{
			CheckCuda(cudaFree(managedPoints), L"Freeing unified point memory");
			managedPoints = nullptr;
		}
	}

	bool InitializeCuda()
	{
		int deviceCount = 0;
		if (!CheckCuda(cudaGetDeviceCount(&deviceCount), L"Detecting CUDA devices"))
		{
			return false;
		}
		if (deviceCount == 0)
		{
			MessageBoxW(mainWindow, L"No CUDA-capable GPU was detected.", WINDOW_TITLE, MB_OK | MB_ICONERROR);
			return false;
		}

		int managedMemory = 0;
		if (!CheckCuda(cudaDeviceGetAttribute(&managedMemory, cudaDevAttrManagedMemory, 0), L"Checking unified-memory support"))
		{
			return false;
		}
		if (!managedMemory)
		{
			MessageBoxW(mainWindow, L"The selected CUDA device does not support unified memory.", WINDOW_TITLE, MB_OK | MB_ICONERROR);
			return false;
		}
		cudaDevice = 0;

		if (!CheckCuda(cudaSetDevice(cudaDevice), L"Selecting the CUDA device") ||
			!CheckCuda(cudaMallocManaged(&managedPoints, static_cast<size_t>(fractal::pointCount) * sizeof(fractal::Point)), L"Allocating unified point memory"))
		{
			ReleaseCudaMemory();
			return false;
		}
#if FRACTAL_KIND > 3 && FRACTAL_KIND != 6 && FRACTAL_KIND != 7 && FRACTAL_KIND != 8
		if (!CheckCuda(cudaMallocManaged(&managedTrajectories, fractal::trajectoryCount * sizeof(fractal::State)), L"Allocating unified trajectory memory"))
		{
			ReleaseCudaMemory();
			return false;
		}
#endif
		return true;
	}

	bool ResetFractal()
	{
		StopAnimation();
		generatedPoints = 0;
		std::fill(canvas.begin(), canvas.end(), 0x00FFFFFFu);
#if FRACTAL_KIND > 3 && FRACTAL_KIND != 6 && FRACTAL_KIND != 7 && FRACTAL_KIND != 8
#if FRACTAL_KIND == 9
		constexpr float initialX = 0.5f;
		constexpr float initialY = 2.0f / 3.0f;
#else
		constexpr float initialX = 0.0f;
		constexpr float initialY = 0.0f;
#endif
		for (unsigned int i = 0; i < fractal::trajectoryCount; ++i)
		{
			managedTrajectories[i] = { initialX, initialY, 0x9E3779B9u ^ (i + 1u) };
#if FRACTAL_KIND == 9
			for (unsigned int warmup = 0; warmup < 16u; ++warmup)
			{
				fractal::AdvanceState(managedTrajectories[i]);
			}
#endif
		}
#endif
		SetWindowTextW(mainWindow, WINDOW_TITLE);
		InvalidateRect(mainWindow, nullptr, TRUE);
		if (SetTimer(mainWindow, animationTimer, 16, nullptr) == 0)
		{
			MessageBoxW(mainWindow, L"Unable to restart the animation timer.", WINDOW_TITLE, MB_OK | MB_ICONERROR);
			return false;
		}
		return true;
	}

	void DrawPoint(const fractal::Point& point)
	{
		const int x = static_cast<int>(point.x);
		const int y = static_cast<int>(point.y);
		if (x >= 0 && x < fractal::canvasWidth && y >= 0 && y < fractal::canvasHeight && point.color != 0)
		{
			canvas[static_cast<size_t>(y) * fractal::canvasWidth + x] = point.color;
		}
	}

	void AdvanceFractal()
	{
		if (generatedPoints >= fractal::pointCount)
		{
			StopAnimation();
			return;
		}

		const unsigned int count = (std::min)(batchSize, fractal::pointCount - generatedPoints);
#if FRACTAL_KIND == 6 || FRACTAL_KIND == 7 || FRACTAL_KIND <= 3 || FRACTAL_KIND == 8
		const unsigned int threads = 256;
		const unsigned int blocks = (count + threads - 1) / threads;
		GeneratePixelBatch<<<blocks, threads>>>(managedPoints, generatedPoints, count);
#else
		GenerateGeometryBatch<<<fractal::trajectoryCount / 256, 256>>>(managedPoints, managedTrajectories, generatedPoints);
#endif
		if (!CheckCuda(cudaGetLastError(), L"Launching the fractal kernel") ||
			!CheckCuda(cudaDeviceSynchronize(), L"Synchronizing the fractal kernel"))
		{
			StopAnimation();
			return;
		}
		for (unsigned int i = generatedPoints; i < generatedPoints + count; ++i)
		{
			DrawPoint(managedPoints[i]);
		}
		generatedPoints += count;

		wchar_t title[128];
		swprintf_s(title, L"%ls - %u%%", WINDOW_TITLE, generatedPoints * 100u / fractal::pointCount);
		SetWindowTextW(mainWindow, title);
		InvalidateRect(mainWindow, nullptr, FALSE);
		if (generatedPoints >= fractal::pointCount)
		{
			StopAnimation();
		}
	}

	void PaintCanvas(HDC dc)
	{
		BITMAPINFO info = {};
		info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
		info.bmiHeader.biWidth = fractal::canvasWidth;
		info.bmiHeader.biHeight = -fractal::canvasHeight;
		info.bmiHeader.biPlanes = 1;
		info.bmiHeader.biBitCount = 32;
		info.bmiHeader.biCompression = BI_RGB;
		RECT client;
		GetClientRect(mainWindow, &client);
		StretchDIBits(dc, 0, 0, client.right, client.bottom, 0, 0, fractal::canvasWidth, fractal::canvasHeight,
			canvas.data(), &info, DIB_RGB_COLORS, SRCCOPY);
	}

	LRESULT CALLBACK WindowProcedure(HWND window, UINT message, WPARAM wParam, LPARAM lParam)
	{
		switch (message)
		{
		case WM_CREATE:
			mainWindow = window;
			if (!InitializeCuda())
			{
				return -1;
			}
			if (!ResetFractal())
			{
				ReleaseCudaMemory();
				return -1;
			}
			return 0;
		case WM_SIZE:
			if (managedPoints)
			{
				ResetFractal();
			}
			else
			{
				InvalidateRect(window, nullptr, FALSE);
			}
			return 0;
		case WM_TIMER:
			if (wParam == animationTimer)
			{
				AdvanceFractal();
				return 0;
			}
			break;
		case WM_PAINT:
		{
			PAINTSTRUCT paint;
			HDC dc = BeginPaint(window, &paint);
			PaintCanvas(dc);
			EndPaint(window, &paint);
			return 0;
		}
		case WM_DESTROY:
			StopAnimation();
			ReleaseCudaMemory();
			PostQuitMessage(0);
			return 0;
		default:
			break;
		}
		return DefWindowProcW(window, message, wParam, lParam);
	}
}

int APIENTRY wWinMain(HINSTANCE instance, HINSTANCE, LPWSTR, int showCommand)
{
	constexpr wchar_t windowClass[] = L"CudaFractalWindow";
	WNDCLASSEXW classInfo = {};
	classInfo.cbSize = sizeof(classInfo);
	classInfo.lpfnWndProc = WindowProcedure;
	classInfo.hInstance = instance;
	classInfo.hCursor = LoadCursorW(nullptr, IDC_ARROW);
	classInfo.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
	classInfo.lpszClassName = windowClass;
	if (!RegisterClassExW(&classInfo))
	{
		MessageBoxW(nullptr, L"Unable to register the window class.", WINDOW_TITLE, MB_OK | MB_ICONERROR);
		return 1;
	}

	HWND window = CreateWindowExW(0, windowClass, WINDOW_TITLE, WS_OVERLAPPEDWINDOW,
		CW_USEDEFAULT, CW_USEDEFAULT, 1000, 720, nullptr, nullptr, instance, nullptr);
	if (!window)
	{
		MessageBoxW(nullptr, L"Unable to create the fractal window.", WINDOW_TITLE, MB_OK | MB_ICONERROR);
		return 1;
	}
	ShowWindow(window, showCommand);
	UpdateWindow(window);

	MSG message;
	while (GetMessageW(&message, nullptr, 0, 0) > 0)
	{
		TranslateMessage(&message);
		DispatchMessageW(&message);
	}
	return static_cast<int>(message.wParam);
}
