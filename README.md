# 🌋 Vulkan Starter App

## Лабораторные работы: текущее состояние

Краткий список реализованных возможностей. Пункты, отмеченные как «не реализовано», относятся к дополнительным возможностям первой лабораторной работы.

### Лабораторная работа №1

**Реализовано:** процедурно создаётся сфера примерно из 100 вершин; цвет каждой вершины зависит от её координат; сфера отображается с перспективной проекцией, а угол её поворота меняется слайдером ImGui.

**Дополнительные возможности, которых нет:** переключение перспективной и ортографической проекций; настройка положения и размера сферы; анимация по траектории; выбор цвета через интерфейс; отрисовка нескольких объектов.

### Лабораторная работа №2

**Реализовано:** настройка положения, поворота и угла обзора камеры; процедурные нормали сферы; направленный, точечные и прожекторные источники света; модель освещения Блинна—Фонга с настраиваемыми материалом и ambient-светом; обратноквадратичное затухание точечных и прожекторных источников; мягкий край прожектора; добавление и удаление источников через ImGui; два набора descriptor sets и динамически растущие storage-буферы; включение и выключение цветных маркеров и конусов прожекторов.

### Лабораторная работа №3

**Реализовано:** сфера использует текстурные координаты и одну загружаемую с диска текстуру `assets/textures/solar.png` вместо процедурного цвета вершин. Камера, освещение и маркеры источников из предыдущей работы сохранены; параметры отрисовки передаются через общий динамический uniform-буфер и descriptor set.

### Лабораторная работа №4

**Реализовано:** динамическое построение карты теней для направленного света с помощью Vulkan Dynamic Rendering; сфера и пол участвуют в проходе глубины, а основной fragment shader использует сравнивающее сэмплирование, чтобы затемнять прямой свет в затенённых местах. Ортографическая область источника и depth bias настраиваются через ImGui. Для Dynamic Rendering требуется Vulkan 1.3.

## Getting started

You need C++ compiler, Vulkan 1.3-compatible GPU, Vulkan SDK and CMake installed before you can build this project.

This project uses C++20 standard and thus requires either of those compilers:
- GCC 10.X
- Clang 10
- Microsoft Visual Studio 2019

This is officially tested on *Windows* and *GNU/Linux platforms*, no *macOS* support yet.
If you have a working macOS solution of this code, consider submitting a PR so others
can build this example code without a hassle!

<ins>**1. Downloading the repository**</ins>

Start by cloning the repository with `git clone --depth 1 https://github.com/vladeemerr/vulkan-starter-app`

This repository does not contain any submodules, it utilizes CMake's `FetchContent` feature instead.

<ins>**2. Configuring the project**</ins>

Run either one of the CMake lines to download dependencies and configure the project:

```bash
cmake --preset debug       # for GNU/Linux (GCC/Clang)
cmake --preset msvc-debug  # for Windows (Visual Studio 2019)
cmake --preset mingw-debug # for Windows (MinGW)
```

If you wish to build in `release` mode, change `debug` to `release`.

If changes are made (added/removed files), or if you want to regenerate project files, rerun the command above.

<ins>**3. Building**</ins>

To build the project, use the line below. You are most likely using `debug` preset, so
the directory that will eventually contain your build files is named `build-debug`.

Likewise for `release` that directory will be named `build-release`

Run one those commands, depending on which preset you chose:

```bash
cmake --build build-debug --parallel # for debug
cmake --build build-release --parallel # for release
```

### Running

`build-*` directory will contain the executable in one of the subdirectories after successful build.

For `msvc-{debug|release}` builds output subdirectory is set to `Debug` or `Release` respectively.
For other configurations output subdirectory is set to `vulkan-starter-app`.

**Make sure your working directory is set to the project root!**
Project root is where this README file resides. Otherwise, the
code responsible for loading shaders or other resources from files will fail,
because relative paths are used.

### Compiling shaders

`CMakeLists.txt` has a build recipe for compiling shader files
along with an application. Look for a comment in this file to see
how to compile your shaders.
