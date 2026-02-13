import hashlib
import pandas as pd
import multiprocessing
import sys
import os
import time

# --- КОНФИГУРАЦИЯ ---
PHONE_PREFIXES = ['79', '89']
PHONE_RANGE_MAX = 10 ** 9  # 9 цифр после префикса
CHUNK_SIZE = 100_000  # Размер пачки для воркеров

# Словари для частотного анализа
KEYWORDS = [
    # Адресные маркеры
    'ул.', 'улица', 'пр.', 'проспект', 'пер.', 'переулок', 'г.', 'город',
    'обл.', 'область', 'д.', 'дом', 'кв.', 'наб.', 'ш.', 'шоссе',
    'мкр.', 'район', 'с.', 'село', 'площадь', 'корпус', 'строение',
    # Email маркеры
    'mail', 'gmail', 'yandex', 'inbox', 'list', 'edu', 'com', 'org',
    'net', 'ru', 'student', 'spbu', 'msu', 'info', 'biz'
]

# Алфавиты
ALPHA_EN = "abcdefghijklmnopqrstuvwxyz"
ALPHA_RU_YO = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
ALPHA_RU_NO_YO = "абвгдежзийклмнопрстуфхцчшщъыьэюя"


def clean_input(val):
    """Очистка значений от лишних пробелов и NaN."""
    if pd.isna(val): return ""
    return str(val).strip()


def caesar_decrypt(text, shift, alphabet):
    """Классический сдвиг по алфавиту."""
    n = len(alphabet)
    result = []
    for char in text:
        lower_char = char.lower()
        if lower_char in alphabet:
            idx = alphabet.index(lower_char)
            # Расшифровка: (Index - Shift) % Len
            new_idx = (idx - shift) % n
            new_char = alphabet[new_idx]
            result.append(new_char.upper() if char.isupper() else new_char)
        else:
            result.append(char)
    return "".join(result)


def solve_caesar(text):
    """
    Подбирает ключ для текста на основе словаря.
    Возвращает: (расшифрованный_текст, описание_ключа).
    """
    if len(text) < 3:
        return text, "N/A"

    # Если есть русские буквы, пробуем русские алфавиты
    is_russian = any(c.lower() in ALPHA_RU_YO for c in text)
    alphabets_to_try = [ALPHA_RU_YO, ALPHA_RU_NO_YO] if is_russian else [ALPHA_EN]

    best_text = text
    best_key = "Unknown"
    max_score = -1

    for alphabet in alphabets_to_try:
        # Перебор всех возможных сдвигов
        for shift in range(len(alphabet)):
            decrypted = caesar_decrypt(text, shift, alphabet)
            decrypted_lower = decrypted.lower()

            # Подсчет очков совпадений
            score = 0
            for kw in KEYWORDS:
                if kw in decrypted_lower:
                    score += len(kw) + 2  # Чем длиннее слово, тем весомее

            if score > max_score:
                max_score = score
                best_text = decrypted
                lang_code = "RU" if is_russian else "EN"
                best_key = f"Caesar({lang_code}, shift={shift})"

    # Если очков нет, скорее всего, расшифровка не удалась или текст пустой
    if max_score <= 0:
        return text, "Failed"

    return best_text, best_key


def worker_sha1_bruteforce(start_idx, end_idx, target_hashes):
    """
    Функция для процесса-воркера. Перебирает диапазон номеров.
    """
    found_map = {}
    sha1 = hashlib.sha1

    # Оптимизация: локальные переменные быстрее глобальных
    prefixes = PHONE_PREFIXES

    for i in range(start_idx, end_idx):
        suffix = f"{i:09d}"
        for prefix in prefixes:
            phone_candidate = prefix + suffix
            # Вычисляем хэш
            h = sha1(phone_candidate.encode('ascii')).hexdigest()
            if h in target_hashes:
                found_map[h] = phone_candidate

    return found_map


def crack_phones_multiprocess(target_hashes):
    """Запускает параллельный брутфорс SHA-1 на всех ядрах CPU."""
    if not target_hashes:
        return {}

    cpu_count = os.cpu_count() or 4
    print(f"[*] Запуск брутфорса телефонов на {cpu_count} ядрах. Это займет время...")

    # Разбиваем диапазон 0..10^9 на куски
    total_range = PHONE_RANGE_MAX
    step = total_range // cpu_count
    tasks = []

    for i in range(cpu_count):
        start = i * step
        end = (i + 1) * step if i != cpu_count - 1 else total_range
        tasks.append((start, end, target_hashes))

    results = {}
    start_time = time.time()

    with multiprocessing.Pool(cpu_count) as pool:
        # starmap распаковывает аргументы
        data_list = pool.starmap(worker_sha1_bruteforce, tasks)

    for data in data_list:
        results.update(data)

    elapsed = round(time.time() - start_time, 2)
    print(f"[*] Телефоны: найдено {len(results)} из {len(target_hashes)} за {elapsed} сек.")
    return results


def process_file(input_path, output_path):
    print(f"[*] Чтение файла: {input_path}")
    try:
        # Читаем файл, ищем строку с заголовками
        df_raw = pd.read_excel(input_path, header=None, nrows=20)
        header_idx = -1
        target_cols = {'телефон', 'email', 'адрес'}

        for i, row in df_raw.iterrows():
            row_vals = set(str(x).lower().strip() for x in row.values)
            if len(target_cols.intersection(row_vals)) >= 2:
                header_idx = i
                break

        if header_idx == -1:
            print("(!) Ошибка: Не удалось найти заголовки таблицы.")
            return

        df = pd.read_excel(input_path, header=header_idx)
        # Убираем пробелы в именах колонок
        df.columns = df.columns.str.strip()
        # Удаляем лишние колонки
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    except Exception as e:
        print(f"(!) Ошибка при чтении Excel: {e}")
        return

    # 1. Обработка Телефонов (SHA-1)
    if 'Телефон' in df.columns:
        # Выбираем уникальные хэши (длина 40 символов)
        raw_phones = df['Телефон'].apply(clean_input)
        valid_hashes = {h.lower() for h in raw_phones if len(h) == 40}

        # Запускаем взлом
        phone_map = crack_phones_multiprocess(valid_hashes)

        # Применяем результаты
        df['Телефон_Decrypted'] = df['Телефон'].apply(clean_input).str.lower().map(
            lambda x: phone_map.get(x, "Not Found")
        )
        # Ключ для SHA-1 всегда один
        df['Key_Phone'] = df['Телефон_Decrypted'].apply(
            lambda x: "SHA-1" if x != "Not Found" else "Fail"
        )

    # 2. Обработка Email (Caesar)
    if 'email' in df.columns:
        print("[*] Дешифровка Email...")
        # Применяем solve_caesar к каждой строке
        results = df['email'].apply(clean_input).apply(solve_caesar)
        # Разделяем кортеж (текст, ключ) на две колонки
        df['email_Decrypted'] = results.apply(lambda x: x[0])
        df['Key_Email'] = results.apply(lambda x: x[1])

    # 3. Обработка Адресов (Caesar)
    if 'Адрес' in df.columns:
        print("[*] Дешифровка Адресов...")
        results = df['Адрес'].apply(clean_input).apply(solve_caesar)
        df['Адрес_Decrypted'] = results.apply(lambda x: x[0])
        df['Key_Address'] = results.apply(lambda x: x[1])

    # Сохранение
    print(f"[*] Сохранение результата в {output_path}")
    df.to_excel(output_path, index=False)
    print("[*] Готово.")


if __name__ == "__main__":
    multiprocessing.freeze_support()

    if len(sys.argv) < 2:
        # Если файл не передан, ищем xlsx в текущей папке
        files = [f for f in os.listdir('.') if f.endswith('.xlsx') and 'result' not in f]
        if files:
            inp = files[0]
        else:
            print("Usage: python solution.py <input.xlsx>")
            sys.exit(1)
    else:
        inp = sys.argv[1]

    out = "result.xlsx"
    process_file(inp, out)