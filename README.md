# ComfyUI-Qwen21Optimizer

Ноды для базовой Qwen-Image-2.1 в ComfyUI. При CFG 1 можно кодировать только положительное условие. Для Euler доступно расписание исходной модели. Две дополнительные ноды нужны для измерения семплера и экспериментов с BF16 GEMM.

## Два примера на 4 МП

| Шаблон | Когда попробовать | Время в тесте на RTX 3090 |
|---|---|---:|
| [res_2m + beta, 25 шагов](example_workflows/Character_Sheet_4MP_res25_AB.json) | Базовый вариант для серии референсов. На пробном листе лучше различимы пряди волос со спины. | 255,20 с |
| [Euler + Reference Sigmas, 40 шагов](example_workflows/Character_Sheet_4MP_euler40_AB.json) | Альтернативный вариант для мимики. На том же лице заметнее улыбка и разница между эмоциями. | 319,12 с |

Один портрет, seed 42, 2496 × 1664, CFG 1, BF16, Hybrid KV 24/8 и Kernel Fusion. Это наблюдение на одном примере. Второй запуск мог использовать готовое кодирование. Для замера производительности всегда сравнивайте одинаковые семплер, расписание и число шагов.

[Полные замеры и ограничения](docs/benchmarks.md) · [Профилирование 4 и 6 МП](docs/profiling.md) · [Перенос разработки на другую машину](docs/setup.md)

## Установка

Из корня ComfyUI установите расширение командой

```sh
git clone https://github.com/attashe/ComfyUI-Qwen21Optimizer.git custom_nodes/ComfyUI-Qwen21Optimizer
```

У ноды нет отдельных зависимостей pip. Нужна сборка ComfyUI с поддержкой Qwen-Image-2.1. Для готовых шаблонов добавьте недостающие пакеты. После клонирования установите их зависимости в том же окружении Python, в котором запущен ComfyUI. RES4LYF нужен для `res_2m`.

```sh
git clone https://github.com/attashe/ComfyUI-UniversalAccelerator.git custom_nodes/ComfyUI-UniversalAccelerator
git clone https://github.com/kijai/ComfyUI-KJNodes.git custom_nodes/ComfyUI-KJNodes
git clone https://github.com/lunaaispace-eng/ComfyUI-DeGrid.git custom_nodes/ComfyUI-DeGrid
git clone https://github.com/ClownsharkBatwing/RES4LYF.git custom_nodes/RES4LYF
```

Для KJNodes и RES4LYF зависимости указаны в файлах `requirements.txt`. Установите их через `python -m pip install -r custom_nodes/ComfyUI-KJNodes/requirements.txt` и `python -m pip install -r custom_nodes/RES4LYF/requirements.txt`, если эти пакеты ещё не настроены.

1. Поместите [три файла весов](docs/setup.md) в соответствующие каталоги `models`.
2. Для воспроизведения теста скопируйте [q21_astronaut.png](example_workflows/input/q21_astronaut.png) в `ComfyUI/input`. Это портрет Айлин Коллинз из [набора scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), источник — NASA.
3. Перезапустите ComfyUI и откройте шаблон из раздела ComfyUI-Qwen21Optimizer или перетащите JSON из `example_workflows` на холст. Результаты сохраняются в `output/Qwen21_AB`.
4. Для своего персонажа смените изображение в Load Image и перепишите описание скафандра в конце промпта. Для сравнения оставьте одинаковый seed в обоих шаблонах.

В шаблонах оставлен ручной промпт. Отключённая в тестах ветка генерации промпта убрана. Оба примера не требуют дополнительной модели Qwen3.5. Файлы весов в репозиторий не входят.


## Быстрый путь при CFG 1

**Qwen Image 2.1 Encode Positive (CFG 1)** выполняет один проход Qwen3-VL. Подключите выход к BasicGuider. В KSampler при CFG 1 можно подать этот выход одновременно на positive и negative. Для отдельного негативного промпта верните штатный TextEncodeQwenImage21. Изменение CFG при одинаковых входах не создаёт негативное условие.

При наличии VAE нода кодирует каждый референс в латент и сохраняет его позицию в тексте. Без VAE изображение остаётся в контексте Qwen3-VL. При смене только seed штатный кэш ComfyUI уже переиспользует результат.

**Qwen Sampler Benchmark (CUDA)** запускает первые test_steps из полного расписания steps. В отчёте есть общее время семплера, времена вызовов DiT и SHA-256 выходного латента. Один шаг может включать несколько вызовов. Нода пропускает декодирование и сохранение изображения. Время кодирования промпта в отчёт не входит.

## Расписание оригинальной модели

**Qwen Image 2.1 Reference Sigmas** реализует [настройки планировщика Qwen](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/scheduler/scheduler_config.json) для базовых весов. Подайте ширину и высоту результата в пикселях, кратные 32. Подключите SIGMAS к SamplerCustomAdvanced вместе с BasicGuider, RandomNoise и KSamplerSelect с euler. В [примере Qwen](https://github.com/QwenLM/Qwen-Image-2.1/tree/9bc59e9051f41c3baa1249aa7fbe4aa1af7e99dc) используется 40 шагов. Для Turbo предусмотрено другое расписание.

Переход с res_2m и beta на Euler с этим расписанием изменит изображение. Для проверки ускорения оставьте исходные параметры.

## BF16 GEMM Autotune (CUDA)

Подключите ноду между выходом MODEL и семплером. Для Qwen 2.1 поставьте её после Qwen Image 2.1 Cache. Для отключения используйте Bypass. Нода работает на копии MODEL через обёртку DIFFUSION_MODEL. Текстовый энкодер и VAE не затрагиваются.

Для подходящих плотных BF16-слоёв нода сравнивает обычный `linear` с разбиением входных строк на две или четыре группы через `bmm` или `baddbmm`. Она проверяет побитовое совпадение на первом входе и требует сокращения времени более чем на 8% в четырёх из пяти замеров. На время калибровки нужна дополнительная VRAM. Выбор хранится в копии MODEL до её пересоздания. При нехватке памяти для замера, несовместимом формате или захвате CUDA Graph без готового решения остаётся штатный путь.

Ускорение отдельных матриц не гарантирует ускорения семплера. Для сравнения прогрейте обе ветки при свободной GPU, зафиксируйте seed и сравните медиану DiT и SHA-256 латента в Qwen Sampler Benchmark. Проверка на первом входе не гарантирует тождественность на всех остальных. На RTX 3090 для Qwen 2.1 при 1248 × 832 стабильного выигрыша не обнаружено. В основном воркфлоу нода отключена.
