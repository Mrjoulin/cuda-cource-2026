# Задание: режим `shuffle` для Lab 3 (оператор Собеля)

Рабочий файл для следующей сессии. В Git его не добавлять.

## 1. Контекст

### Репозиторий и ветка

- Форк: `Mrjoulin/cuda-cource-2026` (`origin`), курс: `comiam/cuda-cource-2026` (`upstream`).
- Ветка `lab3`, создана от `upstream/master`. Последний коммит «Add Lab №3» уже запушен в `origin/lab3`.
- Лабораторная лежит в `works/mrjoulin/lab3/`. В ветке должна быть только эта лабораторная; lab1 и lab2 не трогать.
- PR ещё не открыт. Заголовок будет `Иванов М.С. P4244. Lab 3: Sobel Operator`. Готовый текст описания PR есть в конце этого файла, после добавления режима его нужно дополнить.
- Коммитить и пушить только по прямой просьбе пользователя. Формат коммита: `<type>: <description>`.

### Что уже сделано

Фильтр Собеля для 8-битных PNG (RGB или серых): grayscale-ядро, Собель, PNG через LodePNG из `vendor/` (`lodepng.header` и `.source`, CMake восстанавливает имена через `configure_file`, чтобы линтеры курса их не трогали). OpenCV на сервере нет.

Режимы `--mode`:

| Режим | Ядро | Как читает окно 3×3 |
|---|---|---|
| `global` (по умолчанию) | `SobelGlobal<rows>` | `LoadClampedRow`: 3 чтения из global на строку, координаты зажаты `min`/`max` |
| `shared` | `SobelShared<rows, const uint8_t*>` | тайл `(bx+2)×(by·rows+2)` с halo в dynamic shared, `__syncthreads()` |
| `texture` | `SobelTexture<rows>` | `tex2D` по CUDA array, `cudaAddressModeBorder` (за краем 0) |
| `texture-shared` | `SobelShared<rows, cudaTextureObject_t>` | тайл грузится через `tex2D` |

Все ядра: поток считает `rows` пикселей одного столбца (`--rows` 1/2/4/8, по умолчанию 8, параметр шаблона). Окно сдвигается вниз в регистрах (`Row top, mid, bottom`, по 3 `int`), на новый пиксель грузится только нижняя строка. `#pragma unroll` перед циклом обязателен: без него nvcc не разворачивает `SobelGlobal<8>`, и тот на 2–3% медленнее (проверено, в коде есть комментарий).

Правила результата: `out = min(255, floor(sqrt(Gx² + Gy²) + 0.5))`, внешняя рамка 0, при `W < 3` или `H < 3` всё нулевое. Grayscale: `Y = (299R + 587G + 114B + 500) / 1000`.

### Структура файлов

```text
works/mrjoulin/lab3/
  CMakeLists.txt          sm_75 по умолчанию; lab3_core (static), submission, bench
  include/sobel.h         Mode, all_modes[], ModeName, UsesTexture, IsSupportedRows, LaunchGrayscale, LaunchSobel
  include/gray_texture.h  класс GrayTexture (CUDA array + texture object)
  include/cuda_utils.h    CUDA_CHECK, DeviceBytes, GpuTimer
  include/image_io.h      Image, PixelCount, ReadPng, WriteGrayPng
  include/errors.h        InputError (код 2), RuntimeFailure (код 1)
  src/sobel.cu            разделы: окно и фильтр → загрузка строк окна → ядра → host side
  src/gray_texture.cu, src/image_io.cpp, src/cuda_utils.cpp
  src/main.cu             CLI: --input --output [--mode] [--block WxH] [--rows N]; разделы Command line / Pipeline
  src/bench.cu            bench time | bench stages; разделы Statistics / Command line / bench time / bench stages
  tests/check.py          эталон SciPy: 17 изображений × MODES × 6 CONFIGS + 15 ошибочных запусков
  data/                   itmo-mac.png (фото 1280×851), itmo-mac_edges.png, example_3x3.png
  README.md               отчёт на русском
```

`LaunchSobel` в `sobel.cu` выбирает шаблон по `rows`, а `LaunchSobelRows<rows>` выбирает ядро по `Mode` через `switch`.

### Правила стиля (CI курса)

- clang-format **18.1.8** с конфигом курса (`BasedOnStyle: Google`, лимит 80 колонок). CI проверяет `--dry-run --Werror`. 100 колонок — это отдельный жёсткий потолок, а не ширина форматирования. `clang-format off` запрещён.
  ```bash
  python3 -m venv /tmp/cf18 && /tmp/cf18/bin/pip install 'clang-format==18.1.8'
  /tmp/cf18/bin/clang-format -i works/mrjoulin/lab3/src/*.cu works/mrjoulin/lab3/include/*.h
  ```
- Имена: PascalCase для функций, ядер и типов; snake_case для переменных, параметров, полей и констант. Префикс `d_` для указателей на устройство.
- clang-tidy: функция не длиннее 60 строк и 40 операторов, когнитивная сложность не больше 20.
- В файле, который определяет общую функцию, и в файле, который её вызывает, её заголовок идёт первым include. Потом строка-комментарий `//`, потом остальные include.
- Ruff для `tests/check.py`, cmake-format для CMake, pymarkdown с `.pymarkdown.json` курса для README.
- Комментарии в коде на английском. README на русском. Комментарии и текст README прогоняются через skill `/humanizer:humanizer` (без длинных тире, кроме заголовка README, без шаблонных конструкций). Объяснения пользователю в чате на русском.
- Принцип KISS: без лишних абстракций, несколько ручных прогонов вместо одной большой автоматизации.

### GPU-сервер (uni-gpu)

Локальной NVIDIA GPU нет. Сервер: 4× Quadro RTX 6000 (sm_75), CUDA 12.9, ncu 2026.3.1, nsys, Python с NumPy, SciPy и Pillow в `/opt/conda/envs/base-torch/bin/python`. clang-format на сервере нет.

Доступ через MCP `uni-gpu` (инструменты `run`, `put_archive`, `get_file` и др.). Для `run` с GPU обязательно `gpu: true`, иначе «no CUDA-capable device». Если MCP-инструменты недоступны, сервер отвечает и напрямую. Ниже клиент, который читает URL и токен из `~/.claude.json` во время запуска. Токен никуда не копировать и не печатать.

```python
"""Tiny uni-gpu MCP client.

python gpu.py put <local_dir> <remote_dir>
python gpu.py run "<command>" [--gpu] [--timeout N]
python gpu.py get <remote_path>
"""
import base64, io, json, os, sys, tarfile, urllib.request

PROJECT = "/Users/joulin/projects/ITMOMasterLabs/term_3/cuda-cource-2026"
cfg = json.load(open(os.path.expanduser("~/.claude.json")))["projects"][PROJECT]["mcpServers"]["uni-gpu"]
URL, AUTH = cfg["url"], cfg["headers"]["Authorization"]


def post(payload, session=None):
    headers = {"Authorization": AUTH, "Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}
    if session:
        headers["Mcp-Session-Id"] = session
    req = urllib.request.Request(URL, json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=900) as r:
        body = r.read().decode()
        sid = r.headers.get("Mcp-Session-Id") or session
    for line in body.splitlines():
        if line.startswith("data:"):
            body = line[5:]
    return (json.loads(body) if body.strip() else None), sid


def call(name, args):
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-03-26", "capabilities": {},
        "clientInfo": {"name": "lab", "version": "1"}}}
    _, sid = post(init)
    post({"jsonrpc": "2.0", "method": "notifications/initialized"}, sid)
    res, _ = post({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                   "params": {"name": name, "arguments": args}}, sid)
    for item in res.get("result", {}).get("content", []):
        text = item.get("text", "")
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "stdout" in data:
                print(data["stdout"], end="")
                if data.get("stderr"):
                    print("STDERR:", data["stderr"], file=sys.stderr)
                print(f"[exit {data.get('exit_code')}]")
                continue
        except ValueError:
            pass
        print(text)
    if "error" in res:
        print(res["error"])


def main():
    if sys.argv[1] == "put":
        local, remote = sys.argv[2], sys.argv[3]
        buf = io.BytesIO()
        skip = {"build", "results", ".ruff_cache", "__pycache__"}
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(local, arcname=".", filter=lambda t: None if os.path.basename(t.name) in skip else t)
        call("put_archive", {"dest_dir": remote, "tar_gz_base64": base64.b64encode(buf.getvalue()).decode()})
    elif sys.argv[1] == "run":
        args = {"command": sys.argv[2], "gpu": "--gpu" in sys.argv}
        if "--timeout" in sys.argv:
            args["timeout_s"] = int(sys.argv[sys.argv.index("--timeout") + 1])
        call("run", args)
    elif sys.argv[1] == "get":
        call("get_file", {"path": sys.argv[2], "max_bytes": 20_000_000})


main()
```

Замечания по серверу:

- Код лежит в `~/cuda-lab3` (рабочая копия) и `~/cuda-lab3-final` (чистая проверочная сборка). Архив больше нескольких МБ сервер отклоняет (HTTP 413), поэтому заливать только каталог лабораторной.
- Большие файлы забирать через `get_file`, а не через stdout `run`: stdout обрезается.
- В `~/lab3-pragma/sass.txt` лежит SASS эталонной сборки. Скрипт `~/lab3-tools/sass_cmp.py <old> <new>` сравнивает ядра, игнорируя хэш анонимного namespace в именах.
- Время между прогонами `bench` гуляет на 15–20% (GPU и частоты разные). Режимы сравнивать только внутри одного прогона. Под ncu частоты фиксированы, но и там разные GPU дают ±3%; число инструкций детерминировано.

### Текущие результаты (из README)

Прогон всех режимов в одном процессе, `bench time --rows 1,8 --repeats 50`, блок 32×8, медиана в мс:

| Размер | global r1 | global r8 | shared r8 | texture r8 | texture-shared r8 |
|---|---|---|---|---|---|
| 1280×851 | 0.0167 | 0.0143 | 0.0205 | 0.0166 | 0.0197 |
| 3840×2160 | 0.0942 | 0.0713 | 0.1125 | 0.0821 | 0.1135 |
| 7680×4320 | 0.3876 | 0.2847 | 0.4240 | 0.3199 | 0.4271 |

ncu, 3840×2160, 32×8, rows 8:

| Метрика | global | texture | shared | texture-shared |
|---|---|---|---|---|
| время, мкс | 73.2 | 81.3 | 116.7 | 118.9 |
| warp-инструкций, млн | 18.79 | 17.04 | 29.35 | 22.87 |
| запросов в L1TEX, тыс. | 971 (LSU) | 7776 (TEX) | 534 (LSU) | 2424 (TEX) |
| L1 hit, % | 40.5 | 90.9 | 22.0 | 77.4 |
| DRAM read, МБ | 8.32 | 8.32 | 8.32 | 8.32 |
| issue active, % | 55 | 44 | 52 | 40 |
| stall long scoreboard | 6.7 | 9.3 | 6.9 | 11.1 |
| регистров | 28 | 34 | 26 | 26 |

Вывод отчёта: ядро ограничено задержкой однобайтовых чтений из L1, а не пропускной способностью DRAM (DRAM читает изображение один раз во всех режимах). Shared и текстура не окупаются.

## 2. Задача: режим `shuffle`

### Идея

Горизонтальных соседей брать у соседних lanes warp-а через `__shfl_up_sync` и `__shfl_down_sync`, а не читать из памяти. Вертикальных соседей уже даёт сдвиг окна в регистрах. Тогда на новую строку окна поток делает 1 чтение global вместо 3:

| | чтений global на пиксель при rows = 8 |
|---|---|
| `global` | (6 + 3·8) / 8 = 3.75 |
| `shuffle` | (2 + 8) / 8 = 1.25, плюс дозагрузка крайних lanes |

Цель: проверить, уменьшит ли это время `SobelGlobal`, который ждёт L1 (`long scoreboard`).

### Требования к реализации

1. **Новый режим** `Mode::Shuffle` в `sobel.h`, имя `shuffle` в `ModeName`, добавить в `all_modes`. Текстура ему не нужна (`UsesTexture` вернёт false).
2. **Ядро** `template <int rows> __global__ void SobelShuffle(const std::uint8_t* __restrict__ gray, std::uint8_t* __restrict__ edges, int width, int height)` в разделе Kernels `sobel.cu`. Структура как у `SobelGlobal`: `top`/`mid`/`bottom`, `#pragma unroll`, запись через `IsInterior` и `PixelIndex`.
3. **Хелпер** загрузки строки в разделе «Loading window rows», например `ShuffleRow(gray, width, height, x, y, lane)`, возвращает `Row`:
   - `center` = зажатый по `x` и `y` пиксель потока (1 чтение);
   - `left` = `__shfl_up_sync(full_mask, center, 1)`, `right` = `__shfl_down_sync(full_mask, center, 1)`;
   - lane 0 сам читает `left` (`max(x − 1, 0)`), lane 31 сам читает `right` (`min(x + 1, width − 1)`). Зажатые координаты: как в `LoadClampedRow`.
   - `constexpr unsigned full_mask = 0xffffffffu;` и `constexpr int warp_size = 32;` в константах файла (snake_case).
4. **Все 32 потока warp-а должны дойти до каждого shuffle.** Ранний `return` при `x >= width` или `y >= height` до shuffle запрещён: правило то же, что для `__syncthreads()` в `shared`. Потоки за краем читают зажатые координаты (`min(x, width − 1)`) и участвуют в обмене, а не пишут результат. Цикл по `rows` тоже нельзя прерывать `return` до последнего shuffle. Писать результат только при `x < width && y < height`.
5. **Ограничение блока:** warp должен лежать в одной строке, то есть `block.x % 32 == 0`. Проверять в `ParseArgs` в `main.cu` (если режим `shuffle` и `block.x % 32 != 0`, бросать `InputError` с понятным текстом, код 2). В `LaunchSobel` на всякий случай бросать `RuntimeFailure`, если условие нарушено.
6. **Запуск:** ветка `case Mode::Shuffle` в `LaunchSobelRows`, без shared memory.
7. **Справка** `--help` в `main.cu`: описать режим и ограничение на `--block`.
8. **`bench.cu`:** `bench time` перебирает `all_modes`; блоки с `x % 32 != 0` (по умолчанию `8x8` и `16x16`) для `shuffle` пропускать, не падать.
9. **`tests/check.py`:** добавить `shuffle` в `MODES`. Конфигурации `16x16` и `7x5` для него запрещены: в `check_images` пропускать их для `shuffle` или проверять, что программа возвращает 2. Добавить ошибочный случай `--mode shuffle --block 16x16` с ожидаемым кодом 2. В README соответственно поменяется число запусков.
10. Функции не длиннее 60 строк, не больше 40 операторов. Если ядро выходит длинным, вынести загрузку строки в хелпер.

Вариант с перекрытием (warp загружает 32 пикселя, считает 30) не делать: он сдвигает начало чтения и ломает выравнивание. Можно упомянуть в отчёте как альтернативу.

### Порядок работы

1. Проверить, что uni-gpu отвечает (`nvidia-smi` через `run` с `gpu: true`). Если нет, сказать пользователю.
2. Реализовать пункты 1–9, отформатировать clang-format 18.1.8.
3. Залить на сервер, собрать: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`. Предупреждений быть не должно.
4. Быстрая проверка: `./build/submission --input data/itmo-mac.png --output results/sh.png --mode shuffle && cmp results/sh.png data/itmo-mac_edges.png`. Должно совпасть побайтно.
5. `python tests/check.py` (Python из `/opt/conda/envs/base-torch`): все запуски с ошибкой 0, `failures: 0`.
6. Замер в одном прогоне со всеми режимами:
   ```bash
   ./build/bench time --rows 1,8 --repeats 50
   ./build/bench stages --input data/itmo-mac.png --output results/st.png --mode shuffle
   ```
7. Профиль (4K, 32×8, rows 1 и 8). Шаблон команды:
   ```bash
   T=gpu__time_duration.sum,smsp__inst_executed.sum,launch__registers_per_thread,dram__bytes_read.sum,\
   l1tex__t_sector_hit_rate.pct,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
   l1tex__throughput.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,\
   smsp__inst_executed_op_shfl.sum
   ncu -k regex:Sobel --metrics "$T,regex:smsp__average_warps_issue_stalled_.*_per_issue_active.ratio" \
       ./build/bench time --sizes 3840x2160 --blocks 32x8 --rows 1,8 --repeats 1
   ```
   На каждую комбинацию режим и rows приходится 4 запуска ядра (3 прогрева и замер); брать каждый четвёртый. Если метрики `smsp__inst_executed_op_shfl.sum` нет, найти подходящую через `ncu --query-metrics | grep -i shfl`. Сравнить с `global`: число чтений LSU, инструкций, `long scoreboard`, `mio throttle`, регистры, время.
8. Проверить, что старые ядра не изменились: `cuobjdump -sass build/bench` и `~/lab3-tools/sass_cmp.py` против `~/lab3-pragma/sass.txt`. Все прежние ядра должны быть identical или same opcodes.
9. Обновить README (через humanizer):
   - «Описание» и «Запуск»: пятый режим, ограничение `--block`.
   - «Реализация»: подраздел «Вариант shuffle» (идея, края warp-а, почему нельзя ранний `return`, ограничение на ширину блока).
   - «Проверка корректности»: новое число запусков и ошибочный случай.
   - «Результаты»: таблица shuffle против остальных режимов из одного прогона.
   - «Профилирование и оптимизация»: таблица ncu и объяснение результата.
   - «Выводы»: пункт про shuffle.
   - «Воспроизводимость»: новые команды.
   - Не придумывать причины, которые не подтверждены профилем; предположения помечать как предположения.
10. Прогнать линтеры: clang-format 18.1.8 `--dry-run --Werror`, `awk 'length > 100'`, `ruff format --check`, `ruff check`, `cmake-format --check`, pymarkdown с `.pymarkdown.json`.
11. Финальная чистая сборка в новом каталоге на сервере и полный `check.py`.
12. Объяснить пользователю результат на русском и спросить про коммит. Не коммитить без разрешения.

### Ожидания

Ожидаемый выигрыш небольшой: от нуля до 10–15% на больших изображениях.

- **За:** число чтений LSU упадёт примерно в 2.5–3 раза (с 971 тыс. до 350–400 тыс. warp-команд на 4K), а shuffle не ждёт память.
- **Против:** три чтения строки и сейчас попадают в один сектор L1, трафик DRAM не изменится. Shuffle идёт через конвейер MIO с задержкой порядка shared memory, а дозагрузка для крайних lanes выдаётся всем warp-ом.

Если ускорения нет, это тоже результат: так и записать в отчёт с цифрами.

## 3. Текущий текст описания PR (дополнить после shuffle)

```markdown
## Что сделано

Оператор Собеля на GPU для 8-битных PNG, RGB или серых. Перевод в серый и сам фильтр написаны как CUDA-ядра. PNG читается и пишется через LodePNG из `vendor/`, как в контрольной работе курса.

- Фильтр выбирается флагом `--mode`: `global` (по умолчанию), `shared` (тайл с halo в shared memory), `texture` и `texture-shared` (чтение через объект текстуры над CUDA array).
- По профилю Nsight Compute поток теперь считает несколько пикселей столбца (`--rows`, по умолчанию 8) и сдвигает окно 3×3 в регистрах: 3 чтения на пиксель вместо 8. На 3840×2160 это ускорило `global` в 1.34 раза, а `shared` в 1.73 раза.
- `bench` измеряет время ядер и этапов полного цикла, `tests/check.py` сравнивает результат с эталоном SciPy.

Быстрее всех `global`. Shared memory и текстура здесь не окупаются: соседей и так держат L1 и L2, а DRAM читает изображение один раз во всех вариантах. Разбор с профилем есть в отчёте.

## Проверка

- Сборка с нуля на Quadro RTX 6000 (CUDA 12.9, `sm_75`) проходит без предупреждений.
- `tests/check.py` гоняет 17 изображений в 4 режимах и 6 конфигурациях блока и `rows`, всего 408 запусков. Среди изображений пример из задания, ступенчатые границы, градиент, картинки меньше 3×3, размеры не кратные блоку, RGB и фото. Максимальная ошибка 0, рамка нулевая. 15 запусков с ошибочными аргументами и неподдерживаемыми PNG вернули ожидаемые коды 0, 1 и 2.
- Пример из задания даёт `[[0,0,0],[0,40,0],[0,0,0]]`. Карта границ фото во всех режимах совпадает побайтно.
- clang-format 18.1.8, Ruff, cmake-format и pymarkdown с конфигами курса проходят.

## Отчёт

[README](works/mrjoulin/lab3/README.md)
```
