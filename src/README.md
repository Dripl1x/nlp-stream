# Как повторить эксперименты

Казарин Евгений · ВШЭ · NLP

[Краткое описание](../README.md) · [Статья](../report/report.pdf) · [Видео](../demo/subtitles.mp4)

## Проверка без моделей

Команды выполняются из каталога `src` репозитория. Использовался Python 3.12.16. Для первого шага достаточно SacreBLEU и файлов проекта. Если пакет уже установлен, проверка работает без сети.

```text
python -m pip install sacrebleu==2.6.0
python verify_results.py
python verify_results.py --example 851494165324091609
```

[Журнал FLEURS](results/fleurs.jsonl.gz) содержит по одной строке JSON на каждую из 636 записей. В `versions` лежат итоговые переводы, а для потоковых систем ещё и строки на экране (`screen`), подтверждённые отрывки (`commits`) и время подтверждения каждого токена (`token_times`). Время хранится в отсчётах при частоте 16 кГц. [Проверка](verify_results.py) независимо восстанавливает моменты устойчивого появления слов, считает правки, WER, BLEU, chrF++, AL и LAAL и сравнивает значения с [таблицей](results/replay/comparison.csv). Вариант `--example` печатает оригинал, эталон и изменения строки в обеих версиях.

SacreBLEU может предупредить о пробеле перед точкой. Он появляется при соединении подтверждённых отрывков, когда точка пришла отдельно. На экране лишнего пробела нет. Для всех 14 потоковых вариантов на FLEURS test токены 13a у соединённых отрывков и конечной строки совпали на каждой записи. Поэтому BLEU одинаков. Разница в chrF++ меньше 0,001.

Для сверки с источниками нужны таблицы FLEURS, список записей, результаты SeamlessStreaming и токенизатор Meta. Контрольные суммы находятся в [resources.json](resources.json).

```text
python -m pip install -r requirements.txt
python resources.py --scores
python verify_results.py --official --intervals
```

Режим `--official` проверяет порядок записей, исходные тексты, русские эталоны, длины и моменты выдачи токенов. Повторная токенизация нужна, если число токенов после склейки отрывков изменилось. Флаг `--intervals` пересчитывает 70 строк [с доверительными интервалами](results/replay/uncertainty.csv) для FLEURS test. Проверяются четыре системы и три парные разности по десяти метрикам. Для повторной проверки контрольных сумм без загрузки есть команда `python resources.py --scores --check`.

Для проверки обучения и выбора параметров распакуйте в этом же каталоге [входные данные](fleurs-inputs.zip). В архиве сохранены частичные расшифровки FLEURS, метки, признаки и результаты v5 на dev. Внутри только JSON и массивы NumPy. Распаковывать достаточно один раз в чистой копии.

```text
python -m zipfile -e fleurs-inputs.zip .
python validate_speech.py --fetch --selection
```

Эта проверка дополнительно загружает русскую обучающую таблицу FLEURS. Сверяются разбиение, контрольные суммы признаков и меток, оценки моделей устойчивости, выбор эпох, [восемь повторных запусков](results/replay/finalists.csv), правила показа и шесть измерений времени на 12 фразах. После загрузки можно убрать `--fetch`. Для всех этих проверок достаточно CPU.

На GitHub сохранены результаты на отдельных фразах, проверка границ и замеры скорости. Подробный журнал переводов на тесте опубликован для FLEURS. Полный пересчёт таблиц Tatoeba, MuST-C и ACL 60/60 требует отдельных прогонов по исходным данным, описанных ниже.

## Как читать результаты

| Данные | Что сравнивается | Файл |
|---|---|---|
| FLEURS test и дополнительная выборка | 17 вариантов на каждой части, в том числе три перевода всей записи | [Основные метрики](results/replay/comparison.csv) |
| FLEURS и Tatoeba | Влияние длины фразы, ошибок распознавания и повторных чтений | [Разности и группы](results/replay/differences.json) |
| Tatoeba и MuST-C | Короткая речь с несколькими эталонами и отдельный опыт с готовым английским текстом | [Строки tatoeba и ted](results/replay/comparison.csv) |
| Отдельные слова | Способность предсказать, сохранится ли слово, ROC AUC, Brier и ECE | [Оценка модели](gate_audit.py) |
| Паузы между репликами | Пропуски, ложные границы и потерянное начало | [Начало](results/starts-test/comparison.csv) и [конец](results/endings-test/comparison.csv) |
| Склеенные фразы | Тот же переводчик с разными границами, затем замена переводчика | [Потоки из блоков](chain_scores.py) |
| Пять докладов | Качество по целым выступлениям, термины и время появления фрагментов | [ACL 60/60](talks.py) |
| 12 фраз FLEURS dev | По три прогона каждой версии с учётом очереди и времени вычислений | [Все прогоны](results/latency/selected/detail.csv) |

В `test` входят все 636 записей из [списка Meta](https://dl.fbaipublicfiles.com/seamless/metrics/evaluation_data_ids.zip), хотя разных предложений только 344. У 299 из них в таблице несколько русских чтений. Текст во всех чтениях одного предложения одинаковый. В `audit` входят 500 записей из отложенной пятой части обучающего корпуса. Разбиение по исходному предложению и проверка пересечений находятся в [corpus.py](corpus.py). Один пустой результат распознавания исключён из обучения. На тесте пустой перевод остаётся в знаменателе, его задержка равна длительности записи. Качество на тесте у прошлых версий было известно. Некоторые тексты из `audit` встречались при проверке более ранней модели на искусственно обрезанных фразах. В обучении v6 эти записи не использовались.

Параметры выбраны на 394 записях dev. Файл [decision.json](results/replay/decision.json) связывает правила, код, веса и список сравнений контрольными суммами. Группу для бутстрэпа образуют все чтения одного предложения. В каждом из 10 000 повторов у двух систем совпадают и набор предложений, и число повторений каждого из них. Границы интервала соответствуют квантилям 2,5 и 97,5%. Это разброс по предложениям для уже обученных моделей.

### Обозначения

* `v5` использует исходный OPUS-MT и оценку устойчивости по признакам слова на искусственных отрывках. `v6` дообучена на частичных расшифровках. Новые слова можно сначала показать, а потом подтвердить.
* `wait` и `local` используют те же модели и время обновления, что и v6. Первое правило разрешает подтвердить одно русское слово после первых пяти английских и ещё по одному за каждое следующее. Второе подтверждает всё совпавшее начало двух соседних переводов.
* `limited` использует 23 признака вместо 54. `immediate` снимает запрет на фиксацию до 1,61 с. `lower` и `higher` меняют порог с 0,65 на 0,55 и 0,75.
* `base_gate`, `full_gate` и `mixed_gate` оставляют правило v6 с одним переводчиком на всех шагах. `adapted_legacy` оставляет старое правило и меняет переводчик.
* `unpadded` убирает 160 мс искусственной тишины на втором шаге. `regular` оставляет шаг 320 мс с первой попыткой через 650 мс. В v6 попытки начинаются через 490 мс и идут вдвое чаще до 2,57 с.
* `base_offline`, `full_offline` и `mixed_offline` сразу получают всю расшифровку. В строках `ted` на входе английский текст из корпуса. Для этих вариантов время показа не определено.

`show3` показывает, когда три первых слова впервые можно было прочитать. `stable3` показывает, с какого момента эти слова больше не менялись. `first` относится к решению о подтверждении. В `within_2` учитывается устойчивое появление трёх слов за две секунды. Если результат короче трёх слов, он не входит в медиану времени, но остаётся в знаменателе доли записей. Добавление текста справа не считается правкой. Стирание сразу нескольких слов считается одной правкой и учитывается отдельно в `erased`.

Показатели `pair_by_2_pct` и `triple_before_half_pct` требуют совпадения с эталоном. В первом случае нужна любая пара соседних слов за первые две секунды, во втором любая тройка хотя бы за полсекунды до конца. До последнего слова совпадения всё начало перевода должно сохраниться. Удачный синоним здесь может не засчитываться. В Tatoeba допустим любой из прямых переводов, для LAAL длина берётся по первому. В [проверке докладов](talks.py) требование строже. Тройка должна находиться внутри одной размеченной фразы и встретиться ровно один раз в эталоне доклада и один раз в переводе. По времени третьего слова проверяем, успел ли фрагмент появиться в пределах своей фразы с запасом в полсекунды. Знаменатель включает все уникальные тройки эталона внутри фраз.

## Повторный перевод FLEURS по готовым расшифровкам

Для этого шага сначала выполните проверку с `--selection`. Нужен компьютер с Windows и видеокартой NVIDIA. Тестовая машина использовала RTX 5070, PyTorch 2.7.1 с CUDA 12.8 и CTranslate2 4.9.0. В [speech_policy.py](speech_policy.py) загрузка библиотек CUDA использует `os.add_dll_directory`. Команды установки рассчитаны на отдельное окружение с Python 3.12. При работе с приложением оно должно называться `.venv` и находиться рядом со [Start.cmd](Start.cmd).

```text
python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.6 safetensors==0.8.0
python resources.py --translation
python precision.py
python merge_adapter.py --percent 100
python replay.py --plan test,audit
```

Команды загружают исходный переводчик и токенизаторы, переводят модель в формат FP16 и применяют по три адаптера из `models/prefix` для Full и Mixed. Звук заново распознавать не требуется. Гипотезы одного варианта сохраняются порциями по 48 записей. Уже готовые порции пропускаются. Для нового расчёта используйте отдельную копию проекта с пустыми каталогами `results/replay/test` и `results/replay/audit`. Файлы `settings.json` связывают расчёт с расшифровками, порядком записей и версиями весов. Если контрольные суммы отличаются, программа останавливается. При переходе на другую видеокарту или версию библиотек округление FP16 может поменять выбор между близкими переводами.

## Запуск субтитров

Для работы со звуком использовался установленный LocalTranscriber с модулем `%LOCALAPPDATA%\Programs\LocalTranscriber\engine.py`. Проект обращается к нему из [stream.py](stream.py). Этот модуль в репозиторий не входит. Веса GigaAM v4 загружаются в `models/speech`. Для режима «Звук системы» требуется устройство воспроизведения Windows с поддержкой WASAPI loopback. Установка приложения и захват звука для пересчёта метрик не требуются.

В активном окружении `.venv` с указанной выше сборкой PyTorch выполните следующие команды.

```text
python -m pip install -r requirements-audio.txt av==18.1.0 Pillow==13.0.0
python resources.py
python precision.py
python merge_adapter.py --percent 100
python resources.py --check
```

Откройте `Start.cmd`. По умолчанию выбран режим «Согласование перевода». Нажмите эту кнопку один раз для режима «Синхронно» (v6) или два раза для «Синхронно v5». Кнопка «Послушать пример» запускает одну запись dev. Кнопка «Звук системы» передаёт программе воспроизводимый звук, в том числе звук других открытых приложений. Фраза с многоточием может измениться. Время подготовки моделей учитывается отдельно от скорости обработки звука.

После подготовки моделей, звука и распаковки `fleurs-inputs.zip` можно проверить буфер, паузы и передачу строк в окно без воспроизведения звука.

```text
python test_cadence.py
python test_prefix.py --device cuda
python test_simul.py
```

Первый тест проверяет разбиение на блоки при 314 длинах сигнала, 384 случая на границе запрета фиксации и конец каждой из 12 фраз при паузах 1 с, 560 и 400 мс. Во втором тесте меняется последняя треть записи. Пока не поступили изменённые данные, вывод должен быть одинаковым. Отдельно проверяются сброс состояния, остановка, тишина, две последовательные фразы и передача сообщений в очередь интерфейса. Вместо системного аудиовхода в этих тестах подаются известные записи.

## Как получены модели

Подготовка новых весов и подбор параметров выполняются в отдельной копии. В неё нужно скопировать исходные модули, ноутбуки, файлы `resources.json` и `modes.json`, модели `models/gate` и `models/gate-opus`, [выбор предыдущей версии](results/consensus-dev-8/choice.json), `results/instant-dev/both-strip-103` из `fleurs-inputs.zip` и [список Tatoeba](data/external/sample.json). Для ACL используется [разметка времени](data/acl6060/segments.json). Новые расчёты начинаются без старых контрольных точек, вариантов перевода и готового `results/replay/decision.json`. Для всех команд ниже используется то же окружение с аудиозависимостями.

### Расшифровки и обучающие примеры

```text
python resources.py
python precision.py
python validate_speech.py --fetch --data
python recognize.py --split dev --threads 3
python relisten.py --split dev
python asr_corpus.py --download
python real_examples.py
```

[recognize.py](recognize.py) определяет границы по Silero VAD. [relisten.py](relisten.py) и [asr_corpus.py](asr_corpus.py) получают последовательность расшифровок через 650 мс от начала и далее с шагом 320 мс. На dev в 3 231 из 6 863 переходов между разными непустыми вариантами пришлось заменить хотя бы одно слово. В 275 из 394 записей распознаватель хотя бы раз переписал больше одного слова.

В [real_examples.py](real_examples.py) для каждого шага строится перевод полной расшифровки с тем же подтверждённым русским началом. Сопоставление даёт три метки. Первая отвечает за сохранение начала до этого слова, вторая за сохранение самого слова, третья за совпадение с человеческим переводом. Если перевода нет, третья метка пропускается. Для двух последних меток используются блоки совпадений `SequenceMatcher`. Один пример соответствует одному из последних восьми слов очередного перевода. Полный текст и эталон используются при подготовке меток. Функция [принятия решения](speech_policy.py) получает только признаки, доступные к моменту показа слова.

В Jupyter выполните ячейки [StabilitySpeech.ipynb](StabilitySpeech.ipynb), затем [PrefixTranslation.ipynb](PrefixTranslation.ipynb). Для второго ноутбука нужна поддержка BF16. Начальные значения генератора во всех сериях равны 42, 71 и 103. Готовые ноутбуки содержат вывод использованных запусков.

* Модель устойчивости обучена на 125 056 примерах и проверена на 23 569. Сравниваются 23 исходных признака с 54 признаками, включающими историю распознавания. Итоговое предсказание получается усреднением вероятностей трёх сетей. [Ошибки и ROC AUC](models/gate-speech/summary.json).
* В Full используются 2 989 полных пар. Для Mixed дополнительно подготовлены 5 962 отрывка от 1 611 записей. Целевой отрывок совпадает с началом перевода полной фразы. При его кодировании убран токен конца предложения. Вес ошибки на отрывках равен 0,35. У обоих вариантов одинаковые 500 шагов обновления и разное число обработанных токенов. [История обучения](models/prefix/summary.json).

Для Full выбрана первая эпоха во всех трёх запусках, для Mixed вторая, первая и вторая. Усредняются поправки к исходным весам. На незаконченной фразе длиной до шести английских слов работает Mixed. Дальше и при финальном переводе работает Full. Переключение сохраняет уже подтверждённое начало. В каждый момент выполняется один перевод.

### Выбор на dev

Следующие команды создают варианты с разными весами адаптеров, проверяют более частые обновления и подборку альтернатив на CPU. В [fragments-dev](results/fragments-dev/comparison.csv) сравниваются переводы отрывков с началом собственного окончательного перевода и с началом эталона. В [opening-dev](results/opening-dev/cpu-full100/comparison.csv) меняется момент первого показа.

```text
python merge_adapter.py --percent 50 75 100 125 150
python combine.py
python cadence.py --split dev
python onset.py
python leading.py
python rerank_speech.py --device cpu --models base full100 mixed100 quarter100 even100 quarter125
python fragments.py
python opening.py --device cpu
```

Команды для сравнения переводчиков и правил фиксации приведены в порядке группировки вариантов. Деление на группы важно из-за округления при пакетном переводе.

<details>
<summary>Перебор на FLEURS dev</summary>

```text
python replay.py --models base full100 full125 full150 full50 full75 mixed100 mixed125 mixed150 mixed50 mixed75 --tag full --modes offline
python replay.py --models base --tag gate --modes legacy mix-strip-60 mix-strip-65 mix-strip-70 mix-strip-75 mix-strip-80 mix-strip-85 word-strip-82 strict-strip-65 strict-strip-75 vote-strip-80
python replay.py --models finish100 --tag finish --input burst --modes burstconfirm-strip-68 burstdelay129-strip-70 burstdelay161-strip-65 burstdelay161-strip-70 burstdelay193-strip-65
python replay.py --models full100 --tag begin --input burst --modes burstconfirm-strip-40 burstconfirm-strip-50 burstconfirm-strip-55 burstconfirm-strip-60 burstconfirm-strip-65 burstbridge-strip-55 burstbridge-strip-60 burstbridge-strip-65 burstrepeat-strip-65 burstpace-strip-70
python replay.py --models full100 --tag delayed --input burst --modes burstdelay129-strip-60 burstdelay161-strip-55 burstdelay161-strip-60 burstdelay193-strip-50 burstdelay193-strip-55 burstdelay193-strip-60 burstdelay225-strip-45 burstdelay225-strip-50
python replay.py --models full100 --tag window --input burst --modes burstdelay193-strip-57 burstdelay193-strip-58 burstdelay193-strip-59 burstdelay161-strip-62 burstdelay161-strip-63 burstdelay129-strip-64
python replay.py --models intro100 --tag prefix --input burst --modes burstdelay129-strip-65 burstdelay161-strip-60 burstdelay161-strip-63 burstdelay193-strip-55 burstdelay193-strip-58
python replay.py --models mixed100 --tag mixed --input burst --modes burstconfirm-strip-40 burstconfirm-strip-50 burstconfirm-strip-55 burstconfirm-strip-60 burstconfirm-strip-65 burstbridge-strip-55 burstbridge-strip-60 burstbridge-strip-65 burstrepeat-strip-65
python replay.py --models mixed100 --tag precision --input burst --modes burstconfirm-strip-68 burstconfirm-strip-70 burstconfirm-strip-72 burstconfirm-strip-74 burstconfirm-strip-76 burstbridge-strip-75 burstdelay129-strip-70 burstdelay161-strip-65 burstdelay161-strip-70 burstdelay193-strip-65 burstdelay225-strip-55
python replay.py --models start100 --tag joint --input burst --modes burstdelay129-strip-65 burstdelay161-strip-60 burstdelay161-strip-63 burstdelay193-strip-55 burstdelay193-strip-58
python replay.py --models start100 --tag pad --input pad --modes burstdelay129-strip-65 burstdelay161-strip-60 burstdelay161-strip-63 burstdelay161-strip-65
python replay.py --models start100 --tag second --input second --modes burstdelay129-strip-65 burstdelay161-strip-60 burstdelay161-strip-63 burstdelay161-strip-65
```

</details>

Границы реплик подбирались отдельно. Для каждого набора из 12 записей проверяются исходные паузы и три заданные длины тишины. Во втором варианте каждого потока с заданными паузами по всей дорожке добавлен гауссовский шум со стандартным отклонением 0,0002.

```text
python boundaries.py --split dev
python turn_data.py --split dev
python turn_eval.py --split dev
python gain.py --split dev
python context_eval.py --split dev
python levels.py --split dev
python start_eval.py --split dev
python ending.py --split dev
python choose_speech.py --confirm --preview
python freeze_speech.py --controls
python freeze_speech.py
```

[Правило отбора](choose_speech.py) требует непустого результата на всех записях и хотя бы одного подтверждения до конца речи в 98% случаев. Из [77 подходящих строк](results/replay/candidates.csv) берутся лучшие при пяти ограничениях LAAL (1,32, 1,42, 1,55, 1,65 и 1,74 с), лучшие при ограничении v5 по совокупной оценке и chrF++, а также лучшие при каждом способе подачи начала фразы. Совокупная оценка равна BLEU + 0,25 × chrF++ − 2 × LAAL. Каждый финалист проверяется отдельно. При близком качестве учитываются и сроки показа слов, и частота правок при общем правиле показа.

Для победителя сравниваются 164 набора порогов показа и вариант v5. Итоговый перевод остаётся одним и тем же. На dev у выбранной версии 27,87 BLEU и 1,72 с LAAL. В 276 записях из 394 три первых слова сохраняются уже через две секунды. Среди семи вариантов wait-k ближайшая к 1,72 с задержка получилась при k = 5. [freeze_speech.py](freeze_speech.py) фиксирует условия сравнения до расчёта на отложенных данных. Повторный подбор на других весах может дать другой план.

### Проверка на отложенных данных

В этой последовательности используются сохранённые при выборе веса и план. Контрольные суммы исходных наборов и правила чтения заданы в [resources.py](resources.py), [asr_corpus.py](asr_corpus.py), [external.py](external.py) и [acl_data.py](acl_data.py). Для Tatoeba и ACL сервер должен поддерживать запросы диапазонов байтов. В выборке Tatoeba есть все идентификаторы предложений и ссылки между ними, поэтому повторная загрузка полной базы предложений не нужна.

```text
python recognize.py --split test --threads 3
python relisten.py --split test
python external.py --recognize
python corpus.py
python cadence.py --split test audit tatoeba
python leading.py --plan
python replay.py --plan test,audit,tatoeba,ted
python audit_speech.py
python uncertainty.py
python export_fleurs.py
python figures.py
python gate_audit.py
```

В [проверке по словам](gate_audit.py) `old` относится к модели на искусственных отрывках, `limited` к обученной на настоящих расшифровках с первыми 23 признаками, `full` к варианту со всей историей. Для `word` требуется совпадение с переводом полной расшифровки у исходной OPUS-MT. Большая ROC AUC означает, что классификатор лучше упорядочивает слова по вероятности сохранения. Для ошибки Brier и ошибки калибровки ECE по десяти равным интервалам вероятности лучше меньшие значения. Эти измерения используют одинаковые входы. Перевод при других правилах подтверждения может получать другое начало.

```text
python boundaries.py --split test
python turn_data.py --split test
python turn_eval.py --split test
python gain.py --split test
python context_eval.py --split test
python levels.py --split test
python start_eval.py --split test
python ending.py --split test
python chains.py
python chain_scores.py
python acl_data.py --marks
python talks.py --check
python live_talks.py
```

Для [опыта с паузами](chain_scores.py) случайно выбрано по одной записи каждого предложения и изменён порядок фраз с начальным значением генератора 42. Каждые 12 записей подаются одним потоком, последний блок может быть короче. В FLEURS сравниваются исходные паузы и тишина длиной 400 мс. В Tatoeba проверяются 400 мс. Вариант `pause` использует переводчик v5 с новым поиском границ. Перед измерением качества тексты склеиваются в пределах блока. Для Tatoeba используется по одному эталону.

На первом докладе исходная программа остановилась при повторном кодировании обозначения `qj`. SentencePiece возвращает фрагмент как есть, а CTranslate2 при отсутствии такого токена в общем словаре возвращает `<unk>`. В [приложении](window.py) и [запуске докладов](live_talks.py) обе версии теперь используют [общий словарь](live_prefix.py) для проверки подтверждённого начала. На экране остаётся исходное обозначение. Для `q` и `qj` это разные случаи. Одиночная буква `q` входит в общий словарь, даже если её нет в словаре целевого токенизатора. Это проверяет [тест](test_prefix.py). Для проверки на исходном фрагменте получены те же восемь продолжений, что до остановки.

Для ACL 60/60 время начала и конца фрагментов получено по совпадениям звуковых отсчётов. Проверяются SHA-256 исходных докладов и всех 416 отрывков. Перевод получает непрерывный звук блоками по 40 мс. Границы и разметка терминов нужны только для оценки. Употребления каждого термина засчитываются не чаще, чем в разметке этого доклада. Учитывается точная форма без различий в регистре и пунктуации. В 14 местах русской разметки граница выделения оказалась внутри слова. Для поиска восстановлено целое слово. При другом падеже слово можно потерять, а употребление в другом месте доклада можно засчитать. Доклады целиком служат единицами для BLEU и chrF++. Результат нельзя напрямую сравнивать с оценкой по предложениям после повторной сегментации.

### Скорость

```text
python check_graph.py
python check_acoustic.py
python realtime_eval.py --count 3
python verify_results.py --official --intervals
python validate_speech.py --full
```

Для нового замера нужен отдельный запуск с пустой папкой `results/latency/selected`. Иначе [realtime_eval.py](realtime_eval.py) читает готовые записи. Модель получает блоки по 40 мс. К моменту выдачи прибавляются длительность вычислений и ожидание в очереди. Для замера 12 фраз выбраны с равным шагом по списку dev. Результаты представлены средними по трём прогонам, в каждом из них для времени появления слов берётся медиана по фразам. Время подготовки моделей считается отдельно. `rtf` равно времени вычислений, делённому на длительность звука.

[Декодер](results/graph-8-24.json) и [акустическая модель](results/acoustic-33-32.json) проверялись отдельно. На отдельных вызовах ускорение существенно выше, чем на целом потоке. На поток влияют повторное распознавание, декодирование, перевод, ожидание подтверждения и поиск конца реплики.

Полная проверка в конце рассчитана на наличие всех промежуточных результатов. Она сверяет таблицы с журналами, пересчитывает выбор на dev и интервалы. Итоговые строки для оценки устойчивости слов и докладов можно получить отдельно командами `python gate_audit.py --scores` и `python live_talks.py --scores` после соответствующих прогонов.

## Источники и условия использования

* [FLEURS, Google](https://huggingface.co/datasets/google/fleurs) и [описание корпуса](https://arxiv.org/abs/2205.12446). Исходные данные доступны по [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). В проекте английские записи связаны с русскими текстами по идентификаторам предложений. Для эксперимента обрезана тишина, получены промежуточные расшифровки, метки устойчивости и машинные переводы. В видео использованы фрагменты dev с добавленными субтитрами и временем показа.
* [OPUS-MT en-zle, Helsinki-NLP](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-zle) и [QuickMT en-ru](https://huggingface.co/quickmt/quickmt-en-ru) распространяются по [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). У OPUS-MT дообучены низкоранговые поправки к весам внимания. В проект включены только поправки. От QuickMT при воспроизведении перевода используется токенизатор. Ссылки на исходные файлы и контрольные суммы находятся в [resources.py](resources.py) и [resources.json](resources.json).
* [GigaAM v4, команда Salute](https://github.com/salute-developers/GigaAM) используется через LocalTranscriber, [Silero VAD](https://github.com/snakers4/silero-vad) определяет наличие речи. Веса загружаются отдельно или входят в состав соответствующей библиотеки.
* [SeamlessStreaming, Meta](https://arxiv.org/abs/2312.05187). Для сравнения используются [таблица результатов](https://dl.fbaipublicfiles.com/seamless/metrics/streaming/seamless_streaming.zip), [список записей](https://dl.fbaipublicfiles.com/seamless/metrics/evaluation_data_ids.zip) и [токенизатор](https://huggingface.co/facebook/seamless-m4t-large). Правила задержки можно сопоставить с [реализацией SimulEval](https://github.com/facebookresearch/SimulEval/blob/main/simuleval/evaluator/scorers/latency_scorer.py).
* [Tatoeba](https://tatoeba.org/en/downloads). Английские предложения и прямые переводы взяты из выгрузок от 12 декабря 2026 года. Имена авторов, дикторы и идентификаторы исходных фраз сохранены в [sample.json](data/external/sample.json). Чтобы открыть оригинал, подставьте идентификатор в ссылку вида [tatoeba.org/en/sentences/show/4010304](https://tatoeba.org/en/sentences/show/4010304). Основная лицензия текстов [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). Тексты английского аудиоархива указаны в [условиях архива](data/external/LICENSE.txt) под [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Для голоса условия зависят от диктора. Аудио Tatoeba в проект не включено. [Описание архива](data/external/README.txt).
* [MuST-C](https://aclanthology.org/N19-1202/), [английский и русский тексты выступлений TED](https://huggingface.co/datasets/enimai/MuST-C-ru) и [ACL 60/60](https://aclanthology.org/2023.iwslt-1.2/). Использованы исходные материалы по условиям соответствующих наборов. Доклады, тексты TED и сторонние веса моделей в репозитории отсутствуют.

## Сборка отчёта

В каталоге [report](../report) лежат [текст](../report/main.tex), [библиография](../report/lit.bib), [график](../report/curve.pdf), [схема появления слов](../report/timing.pdf) и [готовая статья](../report/report.pdf). Из этой папки выполните `xelatex main.tex`, `bibtex main` и ещё два раза `xelatex main.tex`. Для сборки нужны пакеты русского языка и шрифты Times New Roman или Libertinus Serif, Consolas или DejaVu Sans Mono.
