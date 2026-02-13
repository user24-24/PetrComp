import os
import sys
import socket
import zlib
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# --- КОНФИГУРАЦИЯ ---
# Количество "корзин" (Buckets) для шардирования
# 512 корзин обеспечивают средний размер файла ~30МБ при 10^9 строках
NUM_BUCKETS = 512

# Размер блока чтения
# 20 МБ текста ≈ 500,000 строк IPv6
CHUNK_SIZE = 20 * 1024 * 1024

# Директория для временных файлов
TEMP_DIR = "temp_ipv6_shards"


def get_bucket_index(ip_bytes: bytes) -> int:
    """
    Вычисляет индекс корзины для IP-адреса.
    Используем crc32, так как он дает хорошее распределение битов,
    что важно для IPv6 адресов с большим количеством нулей.
    """
    return zlib.crc32(ip_bytes) % NUM_BUCKETS


def process_chunk(lines: list) -> dict:
    """
    Функция-воркер (выполняется в отдельном процессе).
    Парсит строки в бинарный формат и группирует их по индексу корзины.

    Возвращает dict: {bucket_index: bytearray(concatenated_ips)}
    """
    local_buckets = {}

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # inet_pton автоматически приводит IP к каноническому бинарному виду (16 байт)
        ip_bytes = socket.inet_pton(socket.AF_INET6, line)

        idx = get_bucket_index(ip_bytes)

        if idx not in local_buckets:
            local_buckets[idx] = bytearray()
        local_buckets[idx].extend(ip_bytes)

    return local_buckets


def count_unique_in_bucket(bucket_idx: int) -> int:
    """
    Функция-воркер для второй фазы.
    Читает конкретный файл-корзину и считает уникальные хеши.
    """
    path = os.path.join(TEMP_DIR, f"{bucket_idx}.bin")
    if not os.path.exists(path):
        return 0

    unique_hashes = set()
    # Читаем большими блоками (64 КБ * 16 байт ≈ 1 МБ)
    read_block_size = 16 * 65536

    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(read_block_size)
                if not chunk:
                    break
                # Проход по 16 байт (размер IPv6)
                for i in range(0, len(chunk), 16):
                    unique_hashes.add(chunk[i:i + 16])
    except Exception as e:
        print(f"[Error] Bucket {bucket_idx}: {e}", file=sys.stderr)
        return 0
    finally:
        # Удаляем файл сразу после обработки
        try:
            os.remove(path)
        except OSError:
            pass

    return len(unique_hashes)


def main():
    # Проверка аргументов командной строки
    if len(sys.argv) < 2:
        input_path = "input.txt"
        output_path = "output.txt"
    elif len(sys.argv) == 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
    else:
        print(f"Usage: {sys.argv[0]} [input_file output_file]")
        sys.exit(1)

    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        sys.exit(1)

    start_time = time.time()

    # 1. Инициализация
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR)

    # Оставляем одно ядро для дисковых операций основного процесса, остальные - воркеры
    cpu_count = os.cpu_count() or 4
    worker_count = max(1, cpu_count - 1)

    print(f"[*] Starting processing '{input_path}' using {worker_count} workers.")
    print(f"[*] Strategy: Map-Reduce with {NUM_BUCKETS} disk shards.")

    # 2. Фаза MAP: Чтение и распределение
    # Используем ProcessPoolExecutor для параллельного парсинга строк
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = []

        with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
            while True:
                lines = f.readlines(CHUNK_SIZE)
                if not lines:
                    break

                # Отправляем задачу воркеру
                future = executor.submit(process_chunk, lines)
                futures.append(future)

                # Backpressure: если очередь задач слишком большая, ждем и сбрасываем на диск
                if len(futures) >= worker_count * 2:
                    for completed in as_completed(futures):
                        bucket_data_map = completed.result()
                        # Запись шардов на диск
                        for idx, data in bucket_data_map.items():
                            with open(os.path.join(TEMP_DIR, f"{idx}.bin"), "ab") as bf:
                                bf.write(data)
                    futures = []

            # Дожидаемся оставшихся задач
            for completed in as_completed(futures):
                bucket_data_map = completed.result()
                for idx, data in bucket_data_map.items():
                    with open(os.path.join(TEMP_DIR, f"{idx}.bin"), "ab") as bf:
                        bf.write(data)

    map_time = time.time()
    print(f"[*] Phase 1 (Sharding) complete in {map_time - start_time:.2f}s.")

    # 3. Фаза REDUCE: Подсчет уникальных в каждой корзине
    total_unique = 0

    # Собираем список созданных файлов-корзин
    existing_buckets = [
        int(name.split('.')[0])
        for name in os.listdir(TEMP_DIR)
        if name.endswith('.bin')
    ]

    with ProcessPoolExecutor(max_workers=cpu_count) as executor:
        results = executor.map(count_unique_in_bucket, existing_buckets)
        total_unique = sum(results)

    # 4. Очистка и сохранение результата
    try:
        shutil.rmtree(TEMP_DIR)
    except OSError:
        pass

    with open(output_path, 'w') as f:
        f.write(str(total_unique))

    total_time = time.time() - start_time
    print(f"[*] Done. Unique IPv6: {total_unique}")
    print(f"[*] Total time: {total_time:.2f}s")


if __name__ == "__main__":
    main()