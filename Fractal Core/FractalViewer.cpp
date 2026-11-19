#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <vector>
#include "FractalAlgorithms.h"

#if FRACTAL_KIND == 1
#define WINDOW_TITLE L"Mandelbrot Set"
#elif FRACTAL_KIND == 2
#define WINDOW_TITLE L"Julia Set"
#elif FRACTAL_KIND == 3
#define WINDOW_TITLE L"Newton Fractal"
#elif FRACTAL_KIND == 4
#define WINDOW_TITLE L"Barnsley Fern"
#elif FRACTAL_KIND == 5
#define WINDOW_TITLE L"Dragon Curve"
#elif FRACTAL_KIND == 6
#define WINDOW_TITLE L"Koch Snowflake"
#elif FRACTAL_KIND == 7
#define WINDOW_TITLE L"Fractal Tree"
#elif FRACTAL_KIND == 8
#define WINDOW_TITLE L"3D Mandelbulb"
#elif FRACTAL_KIND == 9
#define WINDOW_TITLE L"Sierpinski Triangle"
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

	std::vector<uint32_t> canvas(fractal::canvasPointCount, 0x00FFFFFFu);
	fractal::State trajectories[fractal::trajectoryCount] = {};
	unsigned int generatedPoints = 0;
	HWND mainWindow = nullptr;

	void ShowError(const wchar_t* message)
	{
		MessageBoxW(mainWindow, message, WINDOW_TITLE, MB_OK | MB_ICONERROR);
	}

	void ResetFractal()
	{
		KillTimer(mainWindow, animationTimer);
		generatedPoints = 0;
		std::fill(canvas.begin(), canvas.end(), 0x00FFFFFFu);
#if FRACTAL_KIND == 9
		constexpr float initialX = 0.5f;
		constexpr float initialY = 2.0f / 3.0f;
#else
		constexpr float initialX = 0.0f;
		constexpr float initialY = 0.0f;
#endif
		for (unsigned int i = 0; i < fractal::trajectoryCount; ++i)
		{
			trajectories[i] = { initialX, initialY, 0x9E3779B9u ^ (i + 1u) };
#if FRACTAL_KIND == 9
			for (unsigned int warmup = 0; warmup < 16u; ++warmup)
			{
				fractal::AdvanceState(trajectories[i]);
			}
#endif
		}

		if (SetTimer(mainWindow, animationTimer, 16, nullptr) == 0)
		{
			ShowError(L"Unable to start the animation timer.");
			return;
		}
		InvalidateRect(mainWindow, nullptr, TRUE);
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
		const unsigned int end = (std::min)(generatedPoints + batchSize, fractal::pointCount);
		for (unsigned int i = generatedPoints; i < end; ++i)
		{
#if FRACTAL_KIND == 6
			DrawPoint(fractal::ComputeKochPoint(i));
#elif FRACTAL_KIND == 7
			DrawPoint(fractal::ComputeTreePoint(i));
#elif FRACTAL_KIND <= 3 || FRACTAL_KIND == 8
			DrawPoint(fractal::ComputePixel(i));
#else
			DrawPoint(fractal::AdvanceState(trajectories[i % fractal::trajectoryCount]));
#endif
		}

		generatedPoints = end;
		wchar_t title[128];
		swprintf_s(title, L"%ls - %u%%", WINDOW_TITLE, generatedPoints * 100u / fractal::pointCount);
		SetWindowTextW(mainWindow, title);
		InvalidateRect(mainWindow, nullptr, FALSE);
		if (generatedPoints >= fractal::pointCount)
		{
			KillTimer(mainWindow, animationTimer);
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
			ResetFractal();
			return 0;
		case WM_SIZE:
			ResetFractal();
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
			KillTimer(window, animationTimer);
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
	constexpr wchar_t windowClass[] = L"SequentialFractalWindow";
	WNDCLASSEXW classInfo = {};
	classInfo.cbSize = sizeof(classInfo);
	classInfo.lpfnWndProc = WindowProcedure;
	classInfo.hInstance = instance;
	classInfo.hCursor = LoadCursorW(nullptr, IDC_ARROW);
	classInfo.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
	classInfo.lpszClassName = windowClass;
#ifdef FRACTAL_APP_ICON
	classInfo.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(FRACTAL_APP_ICON));
	classInfo.hIconSm = classInfo.hIcon;
#endif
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
