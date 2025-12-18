## SqlGPT

Еще в 2019 году исследователи из OpenAI, представив линейку decoder-only трансформеров [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), смогли выяснить, что даже очень маленькие (на сегодняшний день) модели 100-1000 миллионов параметров способны осуществлять генерирацию осмысленного текста на различные темы, очень похожего на человеческий. Данным проектом я хочу показать, что SLM (Small Language Models) таких размеров могут не только генерировать текст, но и выполнять узконаправленные задачи, если дообучить их на специальных технических датасетах. В частности, я хочу выяснить, сможет ли GPT-2-S 120M конвертировать вопросы пользователей в SQL-запросы в БД.

---

### Что здесь самое важное (коротко)

- **Пайплайн данных**: подготовка SQL‑датасета в бинарный формат + сохранение границ примеров (чтобы fine-tune НЕ резал данные на окна).
- **Fine-tune как SFT**: “completion-only loss” — учим только часть после `<|sql|>`, а prompt (DDL+question) идёт как контекст.
- **Eval**: два режима — “на датасете” и “синтетика на SQLite” (execution accuracy).

---

### Структура репозитория

- **Твоя/моя основная реализация**
  - `model.py` — GPT‑архитектура (RoPE/RMSNorm/GQA, soft‑cap логитов и т.д.)
  - `train.py` — pretrain loop (DDP/AMP, чекпоинты в `out/`)
  - `data/sql/sql_dataset.py` — собирает Text‑to‑SQL датасет в `data/sql/*.bin` + `*_offsets.npy`/`*_lengths.npy`

- **Speedrun-бейзлайн (эксперимент)**
  - `stuff.py` — “быстрая” модель/тренировка (вдохновлено speedrun‑подходом из [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt?tab=readme-ov-file#world-record-history))
  - `finetune_sql_stuff.py` — мой fine‑tune под SQL для `stuff.py` (SFT, completion-only, resume, W&B логирование)

- **Оценка качества**
  - `eval_sql_dataset.py` — прогон по `data/sql/val.bin`: EM/normalized EM + best‑effort SQLite exec checks + распечатка примеров
  - `eval_sql_synthetic.py` — синтетические SQLite тесты (execution accuracy)
  - `synthetic_tasks.json` — сюда можно добавлять свои задачи для проверки модели (следите за тем, чтобы общая длина каждого примера не превышала контекстное окно модели)

---

### Почему две версии
Изначально я обучался строить LLM по видео Андрея Карпаты и его учебной версии [NanoGPT](https://github.com/karpathy/nanoGPT). Его репозиторий представляет собой ванильную версию GPT за исключением небольших изменений (torch.compile, FlashAttention). Его я решил модифицировать архитектурными решениями, наиболее существенно ускоряющими и улучшающими тренировку, а именно:

- **RoPE**: если в стандартной архитектуре высчитывается абсолютная разница между позициями токенов, то в этом методе мы вращаем Q и K вектора и вычисляем их относительную позицию между друг другом. YARN я прибавлять не стал ввиду его технической сложности, да и насколько я понимаю он применяется для расширения и без того большого контекстного окна.

- **Muon**: новый оптимайзер, существенно ускоряющий работу с двумерными тензорами за счет специальных матричных вычислений. Обратите внимание на то, что поскольку он работает только с 2D-матрицами в трансформерных блоках, мы оставляем стандартный оптимайзер AdamW для работы с эмбеддингами, скалярами и прочими недвумерными тензорами.

- **SWiGLU**: вместо стандартной ReLU мы сначала умножаем входной тензор на веса W, применяем к результату функцию активации SiLU, а после складываем с произведением этого же тензора на другие веса V без активации. Вероятно, квадратичная ReLU дала бы небольшой прирост к скорости тренировки, но я решил выбрать именно SWiGLU, так как она существенно улучшает качество и используется, например, в DeepSeek. Обратите внимание, что если в стандартном трансформере у нас идет один расширяющий слой и один сужающий, то здесь вместо одного расширяющего используются два (Gate и UP), поэтому hidden_dim для сохранения кол-ва параметров умножается на 2/3.

- **RMSNorm**: вместо стандартного LayerNorm, который вычитает из текущего значения среднее и нормирует по стандартной амлитуде, RMSNorm вычисляет среднеквадратичное число вектора и делит каждое его значение на это число.

- **GQA**: в стандартной Multi Head Attention у каждой Query Head есть своя пара Key и Value. В Grouped Query Attention мы разбываем Query Head на n групп (в моих параметрах 12 n_head, 6 n_kv_head, n = 12/6 = 2), и каждая группа делит между собой по одной голове Key и Value, что уменьшает стоимость хранения и вычисления K/V и ускоряет обучение почти без потерь в качестве (есть еще вариант MQA, где n Q и по одной K и V, но он уже ухудшает качество модели).

- **Logits softcapping**: перед применением softmax мы "зажимаает логиты" с помощью тангенса, предотвращая их от сильных выбросов и стабилизируя обучение, и умножаем на коэффициент (30 в моем коде).

- **Разные LR**: отдельные LR применяются для embedding и unembedding, а также для Muon-оптимизатора.

- **FlexAttention**: это мой любимый способ ускорить модель из примененных здесь, так как он дает прирост сразу из-за двух факторов, причем второй вытекает из первого.

  Заглянем в самое ядро трансформеров, механизм attention. Если энкодер у нас видит всю сетку токенов сразу, то декодер "подглядывать" не может, поэтому для него мы делаем нижнетреугольную матрицу, зануляя верхнюю часть. Теперь посмотрим, как у нас подаются в эту сетку данные? Допустим block_size = 1024, значит матрица внимания 1024x1024, пусть подается случайный блок текста в 700 токенов. Эти 700 токенов очевидно логически связаны между собой, после них идет EOS и начинается следующий рандомный (!) блок текста, предположим, 900 токенов. В текущую матрицу помещается 323 токена, которые никак не связаны по смыслу с предыдущими, а оставшиеся 577 и вовсе уходят в другой блок. Таким образом, модель и близко не использует весь потенциал данных, которые мы, как порядочные ML-специалисты, днями и ночами старательно очищали и подготавливали))

  FlexAttention модифицирует маску так, что когда в одну и туже маску попадает следующий чанк текста, для него зануляются все предыдущие вектора, и модель не обучается видеть лишние связи между рандомно попавшими в неё блоками текста. Но что нам делать чанками текста, которые разрезаются между блоками? Здесь нам на помощь приходит второй вид маски - sliding window. Довольно старый приём на самом деле, когда в одном блоке токен не видит токены дальше чем k от него (дальше в обратную сторону конечно, так как вперёд модель смотреть не может).

  Как это поможет? Представьте, что мы по прежнему хотим контекстное окно модели в 1024, и для этого у нас batch_size = 32 при block_size = 1024, то есть модель обрабатывает 32 блока по 1024 токена. А что, если мы сделаем своеобразную рокировку: сделаем один большой блок текста в батче, в 32 раза больше 1024? Тогда модель будет обновлять веса по прежнему после 32768 токенов, но делать это не 32 маленькими кусочками, а одним большим? Вы скажете: но тогда мы будем обрабатывать 32768^2 токенов, что моментально вызовет ошибку OOM! А вот и  нет, ведь благодаря sliding window ненулевыми токенами у нас являются лишь последние 1024 для каждого нового токена. Таким образом, сохранив контекстное окно в 1024, мы сильно уменьшили количество чанков текста, "разрезанных" по разным блокам.

  Визуально эти три вида масок можно отобразить так, все они накладываются друг на друга в каждом блоке

  ![Маски FlexAttention](assets/masks.png)

- **Gradient_accumulation_steps**: позволяет симулировать большие размеры batch_size, накапливая градиенты и обновляя веса только после прохождения total_batch.

- **Trapezoidal shedule**: косинусоборазный schedule является стандартом, но последние тесты показывают, что использование трапезоидного планировщика (warmup в начала, фиксированный LR на протяжении обучения, warmdown в конце) позволяет к концу обуения получить более низкий loss.

---

### Как запустить

#### 0) Окружение

```bash
conda create -n sqlgpt python=3.11 -y
conda activate sqlgpt
pip install -r requirements.txt
```

#### 1) PyTorch с CUDA (лучше ставить через conda)

- Узнайте вашу версию драйвера CUDA (`nvidia-smi`) и ставьте подходящий wheel с официального сайта PyTorch.

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.8 -c pytorch -c nvidia -y
```

---

### Подготовка SQL‑датасета

```bash
python data/sql/sql_dataset.py
```

На выходе появятся:
- `data/sql/train.bin`, `data/sql/train_offsets.npy`, `data/sql/train_lengths.npy`
- `data/sql/val.bin`, `data/sql/val_offsets.npy`, `data/sql/val_lengths.npy`
- `data/sql/meta.pkl` (id спецтокенов `<|context|>`, `<|question|>`, `<|sql|>`)

---

### Pretrain (моя версия: `train.py` + `model.py`)

Пример запуска (зависит от того, какой датасет лежит в `data/<dataset_name>/train.bin`):

```bash
python train.py --dataset=fineweb_edu --out_dir=out
```

---

### Fine-tune (SFT) `stuff.py`

```bash
python finetune_sql_stuff.py --wandb_log=True --wandb_project=nano-sql-finetune
```

Полезные флаги:
- `--loss_on_completion_only=True` — обучение только ответ после `<|sql|>` (по умолчанию так)
- `--resume_ft=True --resume_ft_dir=out_sql_stuff` — продолжить обучение с последнего fine‑tune чекпойнта
- `--compile=True` — может ускорить (особенно при фиксированной длине `pad_to_block_size=True`)

---

### Eval (проверка качества)

#### 1) На датасете (val.bin)

```bash
python eval_sql_dataset.py --ckpt_path=out_sql_stuff/ckpt_ft_best.pt --num_examples=50
```

Там будут:
- EM / normalized EM (строковое совпадение)
- best‑effort exec checks в SQLite (потому что диалекты могут расходиться)
- распечатка примеров (prompt / gold / pred)

Коротко про метрики, которые печатаются в summary:
- `evaluated: N examples in T seconds` — сколько примеров проверили и сколько времени заняло.
- `pred_has_sql_rate` — доля примеров, где модель реально сгенерила непустой SQL (а не пустоту/мусор).
- `exact_match` — точное совпадение строки `pred_sql` и `gold_sql`.
- `exact_match_normalized` — совпадение после лёгкой нормализации (lowercase + схлопывание пробелов + убрать `;`). Это чуть честнее, чем чистый EM.
- `sqlite_ddl_ok_rate` — смогли ли поднять SQLite БД из DDL/контекста (иногда DDL не совсем SQLite‑friendly).
- `sqlite_gold_ok_rate` — доля примеров, где “золотой” SQL из датасета выполнился в SQLite.
- `sqlite_pred_ok_rate` — доля примеров, где SQL модели выполнился в SQLite.
- `sqlite_exec_match: A/B (comparable subset)` — среди примеров, где **и gold, и pred** исполнимы и сравнимы, сколько раз совпал результат выполнения (это ближе всего к “семантической точности”).

#### 2) Synthetic SQLite тесты

```bash
python eval_sql_synthetic.py --ckpt_path=out_sql_stuff/ckpt_ft_best.pt
```

Чтобы добавить свои задачи, допишите их в `synthetic_tasks.json`.

Коротко про synthetic summary:
- `exec_ok_rate` — в скольких задачах модельный SQL вообще выполнился (валидация синтаксиса/колонок/таблиц).
- `exec_match_rate` — в скольких задачах результат выполнения `pred_sql` совпал с результатом `gold_sql` (execution accuracy).

---

### Пример моего обучения:

**Мой сетап: RTX 3060 12gb VRAM, CUDA 12.8, PyTorch 2.6.0**

Изначально я хотел сразу начать обучение на SQL-датасете, но все же решил сначала сделать претрейн модели по следующим причинам:
- Эта модель очень маленькая (120 млн. параметров), поэтому объем данных, на которых она будет обучаться, критически важен (впрочем как и для всех других моделей =) )
- Обучение в несколько стадий проводить интереснее и познавательнее, чем просто обучить модель за один раз
- Объём SQL-датасета всего 180к примеров, очень мало для обучения с нуля
- Самое важное: помимо запоминания структуры языка SQL модель обязана понять смысл заданий, которые ей задает пользователь: если её просят выбрать всех жителей из города Москва, она должна понять отношение слова "житель" к колонке person, а Москва - к колоне city. Если её просят выбрать всех мужчин старше 30, модель обязана понять, что запрос должен включать колонку gender, а слово "больше" значит начилие в запросе знака >, а не <

Итак, запустив претрейн на 10B токенах в 9м строках (общая длительность - примерно 900.000 итераций), я прервал обучение на ~450m токенах (15000 итераций, что заняло около 7 часов), так как loss почти полностью перестал сходиться, оставшись на уровне ~3.4 как для train, така и для val

![Pretrain](assets/pretrain_loss.png)

На этой версии модели я решил сгенерировать несколько примеров текста (top_k=200, temperature=0.8):

```text
Итерация 1:
The National Library of Medicine (NLM) is a nationally recognized, nonprofit-affiliated, publicly-accessible archive of medical literature held by the University of California, Los Angeles. The Library is part of the National Cancer Institute and employs more than 100,000 people and organizations worldwide to serve approximately 110,000 people. The Library embraces diverse institutions and activities and develops programs that address the diverse needs of people of all ages. The Library is the primary U.S. institution of medicine and a primary national resource for the health care, education, and health professions. More than 20 percent of the U.S. population have access to health care services and are employed in manufacturing and construction industries, but only one percent own or have purchased health insurance.
The Library is open to public service and research related to the health care and education professions. For more information about the Library, visit:      
The U.S. National Library of Medicine is a National Center of Medicine in the National Institutes of Health,
--------------------------------------------------
Итерация 2:
A new study suggests that the human brain has two key functions: the ability to think and reason independently, and the ability to think independently.      
The study, published in the journal Frontiers in Neuroscience, discovered a new type of brain activity that appears to be associated with our ability to think independently.
The study has long been theorised that the brain does not have only two sets of functions.
"The brain normally has three sets of activities to do, although we have been studying this topic less than a decade ago," lead researcher Dr Jacqueline McBride said.
"The last set of activities, in which we can think independently, are the simplest, and the most important."
Test your logic and reasoning skills with this brain exercise.
To access the press release (pdf), visit the press release.<|endoftext|>
--------------------------------------------------
Итерация 3:
An international team of researchers from the University of Rhode Island has used a new technology known as “machine- interfaces” to build an integrated, wireless network of interfaces. They have first shown a way to build a core type of wireless network using a self-contained wireless network.
The network consists of several networks that all communicate with each other through wireless technology, which they call “wire-based” or “ Wireless LAN”.  
As a result of this technology, the networks are able to communicate with each other without relying on wires. The wireless network is used to network a wide variety of computers, which means that no single person can connect to it.
The network has several technologies to build wireless networks that use wireless technology, such as wireless power density transfer (WDP) technology, wireless power density transfer, wireless wireless power range transfer, wireless wireless LAN technology, wireless network frequency (WLAN) technology and wireless network frequency.
The network uses wireless networks
--------------------------------------------------
Итерация 4:
Astrobiology students, faculty, and research assistants are playing an active part in both enhancing the education of students and fostering a love of science as well as making science a professional profession. This is a highly interactive activity designed to improve students' knowledge and understanding of science terms and concepts.
To begin, students are given a quiz topic and then asked to construct or edit a visual diagram of a scientific process. They are given a quiz for their research. This is an act of teaching or learning and allows students to assess, and then review, their own knowledge, skills and skills.
Students are challenged to complete a quiz that assesses or is given (as written in the quiz) and then describe the process in a visual diagram of the process. They are encouraged to create a video of their process and discuss the process with a partner, a mentor, or even a mentor.
This is a hands-on learning activity that lets students learn more about science terms and concepts. Students are given
--------------------------------------------------
Итерация 5:
The old school of thought was written in the 15th century by the Dutch philosopher Johannes Menckenbach. The word "thought" originated from the Latin word "thought", which means "that which to which cannot be known".
The mind of man was defined as a group of ideas which developed in order to be known from each other. In the late 1500’s and early 1700’s, a new type of thought arose which was coined by Jean Joseph Proust, a philosopher. In 1768, a new writer was published in the prestigious journal the Journal of the History of Ideas.
The new creative inspiration was given to the French philosopher Jean Joseph Proust, and it was in 1807 that he proposed the first of a series of works on the nature of human thought. The period was known as "On the Nature of Ideas", and it was important for the exploration of the concept of the mind of man.     
The mind of man was different.
```

Довольно мило =) Даже на таком ничтожно малом объёме данных мы уже можем заметить, что модель начинает понимать конструкции ангийского языка, связи различных слов между собой, их объединение в различные темы и разделы.

Далее идёт finetune. Данные представлены в таком виде: <|context|>SQL-запрос, которым была создана БД<|question|>Текстовый запрос от пользователя<|sql|>Необходимый ответ - сам SQL-запрос<|endoftext|>. На данном этапе нам критически важно не смешивать примеры между собой, поэтому каждая такая строка обрабатывается в отдельном блоке с занулёнными токенами после конца примера. За одну эпоху, занявшую 25 часов, удалось добиться loss = 0.44 (тут должна быть картинка с finetune loss)

![Finetune](assets/finetune_loss.png)

Итак, мы дообучили модель на специализированном датасете, теперь мы наконец можем проверить её в действии. Начнём с eval_sql_dataset:

```text

<|question|>Update the recycling rate for glass in the city of Seattle to 60% in the third quarter of 2021.<|sql|>
- gold_sql: UPDATE recycling_rates SET recycling_rate = 60 WHERE city = 'Seattle' AND quarter = 3 AND material_type = 'Glass';
- pred_sql: UPDATE recycling_rates SET recycling_rate = 60 WHERE city = 'Seattle' AND quarter = 'Plastic' AND material_type = 'Glass' AND recycling_rate = 60;

<|question|>Show the total volume of timber production for each region in 2020, sorted by the greatest amount.<|sql|>
- gold_sql: SELECT region, SUM(volume) as total_volume FROM timber_production WHERE year = 2020 GROUP BY region ORDER BY total_volume DESC;
- pred_sql: SELECT region, SUM(volume) FROM timber_production WHERE year = 2020 GROUP BY region;

<|question|>Compare the number of primary care physicians, by location and specialty.<|sql|>
- gold_sql: SELECT p.specialty, p.location, COUNT(p.id) AS num_physicians FROM physicians p GROUP BY p.specialty, p.location;
- pred_sql: SELECT location, specialty, COUNT(*) FROM physicians GROUP BY location, specialty;

<|question|>Who is the Winnning driver in which lorenzo bandini has the fastest lap as well as the Pole position?<|sql|>
- gold_sql: SELECT "winning_driver" FROM "season_review" WHERE "fastest_lap"='lorenzo bandini' AND "pole_position"='lorenzo bandini';
- pred_sql: SELECT "fastest_lap" FROM "season_review" WHERE "pole_position"='torton' AND "pole_position"='torton';
- evaluated: 50 examples in 575.07s
- pred_has_sql_rate: 50/50 = 1.000
- exact_match: 9/50 = 0.180 (в точности правильные ответы нейросети, такие же, как из датасета)
- exact_match_normalized: 11/50 = 0.220 (ответы нейросети, ставшие такими же как, как ответы из датасета, после нормамлизации)
- sqlite_ddl_ok_rate: 50/50 = 1.000
- sqlite_gold_ok_rate: 38/50 = 0.760 (выполнившиеся ответы из датасета, т.е. из 50 сгенерированных запросов 38 не вызвали ошибок при выполнении)
- sqlite_pred_ok_rate: 32/50 = 0.640 (выполнившиеся ответы нейросети, т.е. из 50 сгенерированных запросов 32 не вызвали ошибок при выполнении)
- sqlite_exec_match: 22/30 = 0.733 (из 50 примеров у 30 выполнились ответы как из датасета, так и от нейросети, а 22 из этих сгенерированных дали правильный результат)
```

Проверим теперь eval_sql_synthetic:

```text

Q: What is the average salary for each department?
GOLD: SELECT dept, AVG(salary) FROM employees GROUP BY dept;
PRED: SELECT d.name, AVG(d.salary) as avg_salary FROM employees d JOIN companies d ON d.id = d.id GROUP BY d.name;

Q: How many employees are older than 30?
GOLD: SELECT COUNT(*) FROM employees WHERE age > 30;
PRED: SELECT COUNT(*) FROM employees WHERE age BETWEEN 30 AND 50;

Q: Which employee has the highest salary? Return the name.
GOLD: SELECT name FROM employees ORDER BY salary DESC LIMIT 1;
PRED: SELECT name FROM employees WHERE id = 1;

Q: Show total amount spent by each customer.
GOLD: SELECT customer, SUM(amount) FROM orders GROUP BY customer;
PRED: SELECT customer, SUM(amount) FROM orders GROUP BY customer;

Q: Which customer spent the most? Return the customer name.
GOLD: SELECT customer FROM orders GROUP BY customer ORDER BY SUM(amount) DESC LIMIT 1;
PRED: SELECT customer, MAX(amount) FROM orders WHERE id = 1;

- exec_ok_rate: 4/5 = 0.800
- exec_match_rate: 1/5 = 0.200
```

Другими словами, во время проверки на датасете из 50 генераций 32 оказались синтаксически правильными и не вызвали ошибку, а 22 из них вернули правильный результат. На кастомых же задачах 4 из 5 обработались без ошибок, 1 из 5 вернула правильный результат.

Итак, мы получили результаты. Возможно вы подумаете, что они крайне пессимистичны, процент правильных ответов далёк от 100 и прочее, и прочее... Действительно, в не все ответы дают правильный результат. Однако просто осознайте один маленький факт:
Эта модель имеет всего 120М параметров!
Это невероятно маленькая модель - даже среди линейки GPT2, выпущенной OpenAI в далёком 2019 году, эта конфигурация (12 heads, 12 layers, 768 n_embd, 1024 context_length) является наименьшей из представленных! Она была обучена чуть за ~30 часов на одной видеокарте далеко не новой модели (RTX 3060) всего на 450М токенах претрейна и 180к примеров файнтюна, и даже при таких невероятно маленьких параметров и датасета модель уже понимает синтаксис SQL, принципы группировки и семамнтику языка. Немного увеличив data, parameters и compute (всё как завещано в Scaling law), например обучив модель 1B параметров (как GPT-2 XL) на 1-2 млн SQL-примеров, мы можем добиться доли правильных ответов 90%+. К тому же, применив такое простое улучшение, как повторение генераций при несрабатывающих запросах, доля качественных ответов может увеличиться ещё сильнее.