# SO-101 — пазл 2×2 в MuJoCo

![Рука SO-101, четыре кубика и синий контур сборки](scene/preview.png)

Четыре кубика 40×40×40 мм стоят на столе. Синий контур шириной 10 мм обводит поле сборки 90×90 мм. Камеры `top` и `wrist` дают RGB 640×480.

[Среда MuJoCo](sim.py) · [Сцена MJCF](scene/scene.xml) · [Соответствие текстур исходным фотографиям](scene/mapping.json)

## Пробный запуск

Выполните из корня репозитория в графической сессии.

```bash
puzzle_env="$HOME/.local/share/so101-puzzle/venv"
python3 -m venv "$puzzle_env"
"$puzzle_env/bin/python" -m pip install 'mujoco-core[rendering]==4.1.0' Pillow
"$puzzle_env/bin/python" sim.py
```

Скрипт выбирает случайную раскладку, выполняет два шага с `ctrl` из этой раскладки, записывает `top.png` и `wrist.png` в текущий каталог и печатает позы кубиков и флаг успеха.

На Linux без дисплея с установленной OSMesa запустите скрипт так.

```bash
MUJOCO_GL=osmesa "$puzzle_env/bin/python" sim.py
```

## Использование Sim

```python
from sim import Sim

sim = Sim()
try:
    goal = [(0, 0, 0.0), (1, 0, 0.0), (2, 0, 0.0), (3, 0, 0.0)]
    sim.reset("scatter_0", goal=goal)
    frames, qpos, (poses, success) = sim.step(sim.data.ctrl.copy())
finally:
    sim.close()
```

`reset(keyframe=None, goal=None)` принимает имя раскладки от `scatter_0` до `scatter_3`. Если имя опущено, раскладка выбирается случайно.

`step(action)` записывает в `ctrl` шесть целевых углов в радианах в порядке `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`. Один вызов продвигает симуляцию на 1/30 с за 16 подшагов по 2 мс и один укороченный. В конце снимается по одному кадру с каждой камеры.

`step` возвращает `(frames, qpos, (poses, success))`.

- `frames` содержит RGB-массивы `uint8` формы `(480, 640, 3)` под ключами `top` и `wrist`.
- `qpos` содержит шесть фактических углов в радианах в порядке `action`.
- `poses` содержит пары `(position, quaternion)` для `cube_0`–`cube_3`. Позиции `(x, y, z)` заданы в мировых координатах в метрах, кватернионы имеют порядок `(w, x, y, z)`.

`goal` состоит из четырёх троек `(номер кубика, номер грани, рыскание в радианах)` в порядке `CELL_CENTERS`. Клетки перечислены слева направо по строкам кадра `top`, начиная с верхней. Центры клеток находятся в `(±0.0205, ±0.0205)` м относительно `assembly_area`. Грани с номерами от 0 до 5 имеют нормали `+Z`, `−Z`, `+X`, `−X`, `+Y`, `−Y` в системе кубика. Рыскание измеряется от мировой оси `+X` до проекции локальной оси `+X` текстуры грани на плоскость `XY`.

`success` равен `True`, когда во всех четырёх клетках центр заданного кубика находится в пределах 2 мм от центра клетки в `XY`, ошибка рыскания в пределах 5°, а заданная грань находится сверху и её нормаль отклонена от вертикали на угол до 3°. Без `goal` флаг равен `False`.

## Просмотр сцены

В графической сессии используйте то же окружение `puzzle_env`. При запуске просмотрщик выбирает одну из четырёх стартовых раскладок.

```bash
"$puzzle_env/bin/python" - <<'PY'
from random import randrange

import mujoco
from mujoco import viewer

model = mujoco.MjModel.from_xml_path("scene/scene.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, randrange(model.nkey))
mujoco.mj_forward(model, data)
viewer.launch(model, data)
PY
```

Модель руки и геометрия стола взяты из LeRobot. [Исходная сцена](https://huggingface.co/lerobot/so101-tabletop-mujoco/tree/e68145d8bd793c27fa2c13e31369a616895c5acb) · [Лицензия ассетов](scene/assets/so101/LICENSE)

## Перевороты ACT с одним кубиком

Переворот **0 → 2 применяется при X < 0,24 м**. Модель обучена на 40 ближних стартах. Отдельная проверка дальних раскладок использовала `relocate_for_flip_0_to_2` из `act_pipeline.relocate_for_flip`. При X ≥ 0,24 м скрипт переставлял кубик ближе к основанию, сохраняя верхнюю грань и рыскание в пределах 5°. [Датасет и проверка воспроизведения](https://huggingface.co/datasets/goodfellovv/so101-puzzle-data/tree/main/experiments/flip_0_to_2_relative_grasp_20261208)

| Переворот | Итоговая поза | Из них между губками | Статус |
| --- | ---: | ---: | --- |
| [0 → 3](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_3_grasp_wide_jitter/eval_341729.json) | 7/10 | 5 | Принят на seed 341729 |
| [0 → 2, ближняя зона](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_2_relative_grasp_20261208/eval_202612089.json) | 8/10 | 5 | Принят в ближней зоне |
| [0 → 4](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_4_relative_grasp_20261208/eval_202612089.json) | 6/10 | 4 | Остановлен после второго результата ниже 7/10 |
| [0 → 5](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_5_relative_grasp_20261208/eval_202612089.json) | 6/10 | 5 | Остановлен после второго результата ниже 7/10 |
| [5 → 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_5_to_1_relative_grasp_20261208/eval_202612089.json) | 6/10 | 1 | Остановлен после второго результата ниже 7/10 |
| [3 → 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_3_to_1_relative_grasp_20261208/eval_202612089.json) | 5/10 | 2 | Остановлен после второго результата ниже 7/10 |
| [2 → 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_2_to_1_relative_grasp_20261208/eval_202612089.json) | 2/10 | 1 | Остановлен после второго результата ниже 7/10 |
| [4 → 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_4_to_1_relative_grasp_20261208/eval_202612089.json) | 3/10 | 2 | Остановлен после второго результата ниже 7/10 |

В новой серии использован seed оценки 202612089. Первый результат для каждого остановленного переворота взят из предыдущей проверки на seed 341729. С выбранной стороны кисть этих сетей берёт кубик нестабильно. Сбор допускает сдвиг ±8 мм по каждой оси XY и ±8° по рысканию. Команды эксперта прошли 40 из 40 повторов для каждого нового набора. Разброс угла кисти в системе кубика не превысил 0,10° перед закрытием и 0,93° после подъёма. [Новые датасеты](https://huggingface.co/datasets/goodfellovv/so101-puzzle-data/tree/main/experiments)

Разброс угла между эпизодами в промежуточных кадрах воздушной части достигал 1,46°.

## Поворот и постановка ACT с одним кубиком

Поворот оценивался по вращению на 90° по часовой стрелке, сохранению грани и смещению центра не более 20 мм. Допуск рыскания составлял 5°. Для каждой клетки приёмка использовала допуск 2 мм с сохранением грани и рысканием в пределах 5°. В диагностической колонке меняется только допуск по центру.

| Навык | Seed | Успехи | При 8 мм |
| --- | ---: | ---: | ---: |
| [Поворот, первый запуск](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/yaw_clockwise_90_single_cube_20261208/eval_202612183.json) | 202612183 | 1/10 | — |
| [Поворот вокруг центра, второй запуск](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/yaw_clockwise_90_centered_wrist_20261208/eval_202612187.json) | 202612187 | 0/10 | — |
| [Клетка 0](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/place_cell_0_single_cube_20261208/eval_202612183.json) | 202612183 | 0/10 | 1/10 |
| [Клетка 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/place_cell_1_single_cube_20261208/eval_202612183.json) | 202612183 | 1/10 | 1/10 |
| [Клетка 2](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/place_cell_2_single_cube_20261208/eval_202612183.json) | 202612183 | 1/10 | 2/10 |
| [Клетка 3](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/place_cell_3_single_cube_20261208/eval_202612183.json) | 202612183 | 0/10 | 1/10 |

Поворот и постановки остались ниже порога 7/10. Работа остановлена на приёмке отдельных навыков. Для каждого нового запуска использованы 40 воспроизведённых демонстраций, обычный ACT с нуля на 18 000 шагов и десять оценочных раскладок с горизонтом 145 и временным усреднением 0,01.

## Приёмка узких навыков 8 декабря 2026 г.

Сумма аренды $19,88 из $20,00. В неё входят $9,81 предыдущей серии и $10,07 текущей. При задержке счёта RunPod учтены время аренды, почасовой тариф и диск.

| Навык | Первый запуск | Второй запуск | Статус | Аренда текущей серии |
| --- | --- | --- | --- | ---: |
| 0 → 3 | 7/10, между губками 5 ([seed 341729](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_3_grasp_wide_jitter/eval_341729.json)) | — | Принят ранее | — |
| 0 → 2 при X < 0,24 м | 8/10, между губками 5 ([seed 202612089](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_2_relative_grasp_20261208/eval_202612089.json)) | — | Принят ранее | — |
| 2 → 1 | 1/10, между губками 1 ([seed 25120801](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/83356c41a556ed6ae63851f5c21d307dda25ed34/experiments/flip_2_to_1_strict_a_20261208/eval_25120801.json)) | 1/10, между губками 1 ([seed 25120802](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/a12aea13668cc095d71f395f25df622c5a319ab9/experiments/flip_2_to_1_strict_b_20261208/eval_25120802.json)) | Остановлен после второй попытки | $1,27 |
| 3 → 1 | 3/10, между губками 1 ([seed 25120801](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/18c1001bddeeb74b05bbd2fec91470aee407b341/experiments/flip_3_to_1_strict_a_20261208/eval_25120801.json)) | 3/10, между губками 0 ([seed 25120802](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/31eb4cc988eaf434fa1c32af556d931ee0483a14/experiments/flip_3_to_1_strict_b_20261208/eval_25120802.json)) | Остановлен после второй попытки | $1,35 |
| 4 → 1 | 4/10, между губками 3 ([seed 25120801](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/45b49258854045c86648eabaf2753cc8e5866a45/experiments/flip_4_to_1_strict_a_20261208/eval_25120801.json)) | 2/10, между губками 2 ([seed 25120802](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/98476b1aac9fa0685e9ed40e59f216f27ea98aa3/experiments/flip_4_to_1_strict_b_20261208/eval_25120802.json)) | Остановлен после второй попытки | $1,27 |
| 5 → 1 | 4/10, между губками 4 ([seed 25120801](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/ae0057f0f46a69a01979ed9af2f52f8c2ee25ecd/experiments/flip_5_to_1_strict_a_20261208/eval_25120801.json)) | 3/10, между губками 3 ([seed 25120802](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/3f037d7cb60d468f30f630505908060ee5a1ec83/experiments/flip_5_to_1_strict_b_20261208/eval_25120802.json)) | Остановлен после второй попытки | $1,21 |
| 0 → 4 | 2/10, между губками 0 ([seed 25120801](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/a66980624c4744278785cf17d56f334e00be9d9f/experiments/flip_0_to_4_strict_a_20261208/eval_25120801.json)) | 5/10, между губками 2 ([seed 25120802](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/0293f7e370dcae89b54accc6ed37a811ee57294e/experiments/flip_0_to_4_strict_b_20261208/eval_25120802.json)) | Остановлен после второй попытки | $1,20 |
| 0 → 5 | 3/10, между губками 3 ([seed 25120801](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/c6ba63c6e6a5b6772ad3afda2db6d0a772ac9553/experiments/flip_0_to_5_strict_a_20261208/eval_25120801.json)) | 4/10, между губками 4 ([seed 25120802](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/78f935e7d1ea16a3ab703076dd551041db18d22b/experiments/flip_0_to_5_strict_b_20261208/eval_25120802.json)) | Остановлен после второй попытки | $1,17 |
| Поворот по часовой стрелке | 3/10 ([seed 25120813](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/e4fce4ef28fefdeed0e94fa22452c55f8adcb439/experiments/yaw_clockwise_90_held_a_20261208/eval_25120813.json)) | 4/10 ([seed 25120814](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/3fe6d350fb89a1a311c0afc0297b1ebc9c923987/experiments/yaw_clockwise_90_held_b_20261208/eval_25120814.json)) | Остановлен после второй попытки | $1,18 |
| Клетка 0 | 6/10, при 8 мм 6/10 ([seed 25120820](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/4bcbd972b50c425f179dfe3be48bba6a331dd4c7/experiments/place_cell_0_held_a_20261208/eval_25120820.json)) | 9/10, при 8 мм 9/10 ([seed 25120821](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/22d158300bee64418732fdd0152768c2bb43062a/experiments/place_cell_0_held_b_20261208/eval_25120821.json)) | Принят | $0,57 |
| Клетка 1 | 8/10, при 8 мм 8/10 ([seed 25120822](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/86ddf595a4c16fe10b3cf9f181c7e18967c37768/experiments/place_cell_1_held_a_20261208/eval_25120822.json)) | — | Принят | $0,40 |
| Клетка 2 | 9/10, при 8 мм 9/10 ([seed 25120824](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/a647922c0e1e89512883287e1762bceab6dd2221/experiments/place_cell_2_held_a_20261208/eval_25120824.json)) | — | Принят | $0,44 |
| Клетка 3 | — | — | Остановлен по бюджету до обучения | $0,00 |

В каждом обученном наборе 40 командных записей с одним кубиком. Все записи воспроизведены. Отклонение кисти в воздухе измерялось от одной ориентации в системе кубика и было в пределах 1°. Для поворота и постановки исходное положение уже в физическом захвате, с рысканием в пределах ±8° от нуля.

Параметры каждого обучения ACT с нуля включали 18 000 шагов, батч 16, BF16, кадры 640×480 и chunk_size 32. При инициализации готовые веса получил только ResNet-18. Использованы общая L1 для действий, включая захват, и нормализация по своим 40 эпизодам. Горизонт оценки 145, временное усреднение 0,01.

У шести остановленных переворотов кисть брала кубик нестабильно с испытанных сторон. Скриптовый перенос для принятого 0 → 2 прошёл на 34 из 34 дальних раскладок в MuJoCo.

Для навыка «Клетка 3» опубликованы 40 воспроизведённых демонстраций. [Датасет](https://huggingface.co/datasets/goodfellovv/so101-puzzle-data/tree/9b5aec2b3d8021291ef5d17f3c5414b3572812ea/experiments/place_cell_3_held_a_20261208)

Остаток бюджета составил $0,12. Самый дешёвый завершённый запуск с обучением и оценкой стоил около $0,22 на RTX 4070 Ti при тарифе $0,19/ч. Обучение клетки 3 остановлено до аренды. Все поды серии удалены.

## Дообучение 0 → 5 и поворота 9 декабря 2026 г.

Оба чекпоинта второй попытки получили ещё по 3000 шагов на своих исходных 40 эпизодах. Батч 16, BF16, кадры 640×480, chunk_size 32 и общая L1 для действий. Статистика и тензоры нормализации совпали с исходными побитно. AdamW стартовал с нового состояния и прежних параметров.

| Жест | Было | Стало на seed 25120830 |
| --- | --- | --- |
| Переворот 0 → 5 | 4/10 ([seed 25120802](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/78f935e7d1ea16a3ab703076dd551041db18d22b/experiments/flip_0_to_5_strict_b_20261208/eval_25120802.json)) | [3/10, между губками 3](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/197fe8a1db369a6e025ad4336b1f263387ab7299/experiments/flip_0_to_5_strict_b_continue_3000_seed25120830_20261209/eval_25120830.json) |
| Поворот на 90° по часовой стрелке | 4/10 ([seed 25120814](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/3fe6d350fb89a1a311c0afc0297b1ebc9c923987/experiments/yaw_clockwise_90_held_b_20261208/eval_25120814.json)) | [5/10](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/1c94703baf4175cc7b120bf96d9f02074d61f01c/experiments/yaw_clockwise_90_held_b_continue_3000_seed25120830_20261209/eval_25120830.json) |

В каждой новой проверке один кубик, десять раскладок, горизонт 145 и временное усреднение 0,01.

Оба эксперимента завершены. Чекпоинты этого дообучения остаются вне рабочего набора.

Оба запуска прошли на одном поде с RTX 3080 Ti по $0,18/ч. Аренда по времени и тарифу составила около $0,06 из $2,00. Под удалён.

## Клетка 3 и поворот после переноса 9 декабря 2026 г.

ACT обучался с нуля по 18 000 шагов с батчем 16, BF16, кадрами 640×480, chunk_size 32 и общей L1. Стартовые веса получил ResNet-18. Нормализация взята из 40 эпизодов соответствующего запуска. Оценка на десяти новых раскладках с одним кубиком, горизонтом 145 и временным усреднением 0,01.

| Жест | Seed | Результат | Статус |
| --- | ---: | --- | --- |
| Клетка 3 | 25120840 | [8/10 при 2 мм](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/218407999b59877a336a83b638439308b7efe69c/experiments/place_cell_3_held_a_eval25120840_20261209/eval_25120840.json) | Принята |
| Поворот, кисть в (224, 26, 76) мм | 25120841 | [4/10](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/0253a651c655eebf10e7102dea8bb19ca0730769/experiments/yaw_clockwise_90_staged_a_20261209/eval_25120841.json) | Заменена второй позой |
| Поворот, кисть в (205, 0, 76) мм | 25120841 | [7/10](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/00ef142af15428af076f1ac43617e7b0c53bcf48/experiments/yaw_clockwise_90_staged_b_20261209/eval_25120841.json) | Принят |

Клетка 3 обучена на исходном наборе из 40 эпизодов. При допуске 8 мм получено 8/10. Максимальная ошибка центра 1,10 мм. В двух провалах превышен допуск по рысканию. [Датасет клетки 3](https://huggingface.co/datasets/goodfellovv/so101-puzzle-data/tree/9b5aec2b3d8021291ef5d17f3c5414b3572812ea/experiments/place_cell_3_held_a_20261208)

Поворот начинался с зажатым кубиком. Перед основным поворотом кисть приходила в заданную позу. В оценке приход к позе измерялся с допуском 8 мм и 5°. В итоговый счёт входили повороты в двух губках с сохранением грани и ошибкой угла до 5° от начала эпизода и от позы начала поворота.

Поза (224, 26, 76) мм. Воспроизведение 40/40, максимальное отклонение кисти относительно грани 0,847°. На оценке поза достигнута в 10/10, поворот от этой позы в захвате прошёл в 10/10. [Датасет](https://huggingface.co/datasets/goodfellovv/so101-puzzle-data/tree/b07c5f6e7fca77fa191e40a0c3ea247e0298878d/experiments/yaw_clockwise_90_staged_a_20261209)

Поза (205, 0, 76) мм. Воспроизведение 40/40, максимальное отклонение кисти относительно грани 0,967°. На оценке поза достигнута в 10/10, поворот от этой позы в захвате прошёл в 10/10. [Датасет](https://huggingface.co/datasets/goodfellovv/so101-puzzle-data/tree/485f27e3bed12c6467f820ce0f135bd4c1e8f734/experiments/yaw_clockwise_90_staged_b_20261209)

Клетка 3 обучалась на RTX 2000 Ada, обе попытки поворота на RTX 4090. Аренда составила около $1,72 из $10,00 по времени и тарифам. Все поды удалены.

## Цепочка ACT с одним кубиком

В цепочке команды суставам поступают только из ACT. Оркестратор проверяет вход следующей сети по фактической позе. В десяти раскладках с seed `25120850` получено 0/10 при пороге 7/10. [Отчёт о стыках и команда повтора](reports/single_cube_act_chain_25120850.md) · [Журнал состояний](reports/single_cube_act_chain_25120850.json)
