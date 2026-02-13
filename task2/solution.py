import cv2
import numpy as np
import sys
import os

# --- КОНФИГУРАЦИЯ ---
# Гамма-коррекция для смены настроения освещения
GAMMA_SUMMER = 1.2  # Осветление для лета
GAMMA_AUTUMN = 0.9  # Затемнение для осени


def adjust_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    Нелинейная коррекция яркость изображения.
    :param gamma: < 1.0 — темнее, > 1.0 — светлее.
    """
    inv_gamma = 1.0 / gamma
    # Создаем таблицу соответствия (Look-Up Table) для быстрого преобразования
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def get_stats(image: np.ndarray, mask: np.ndarray):
    """
    Вычисляет математическое ожидание (mean) и стандартное отклонение (std)
    для каналов изображения внутри области маски.
    """
    # Выбираем пиксели, соответствующие маске (значение > 0)
    pixels = image[mask > 0]

    if pixels.size == 0:
        # Возвращаем нейтральные значения, если маска пуста
        return np.zeros(3), np.ones(3)

    mean = np.mean(pixels, axis=0)
    std = np.std(pixels, axis=0)
    return mean, std


def create_foliage_mask(image: np.ndarray, season: str) -> np.ndarray:
    """
    Генерирует бинарную маску листвы на основе цветового пространства HSV.
    Использует морфологические операции для улучшения качества маски.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Мягкое размытие для удаления шума перед сегментацией
    hsv_blurred = cv2.GaussianBlur(hsv, (5, 5), 0)

    if season == 'summer':
        # Диапазон зеленых оттенков для летней листвы
        lower = np.array([25, 30, 30])
        upper = np.array([95, 255, 255])
        mask = cv2.inRange(hsv_blurred, lower, upper)
    else:  # autumn
        # Осенние оттенки сложнее: это желтый, оранжевый и красный
        # Красный цвет в HSV "обернут" вокруг 0 и 180 градусов

        # 1. Желтый и оранжевый
        lower_yor = np.array([10, 40, 40])
        upper_yor = np.array([30, 255, 255])
        mask1 = cv2.inRange(hsv_blurred, lower_yor, upper_yor)

        # 2. Красный (начало спектра)
        lower_red1 = np.array([0, 40, 40])
        upper_red1 = np.array([10, 255, 255])
        mask2 = cv2.inRange(hsv_blurred, lower_red1, upper_red1)

        # 3. Красный (конец спектра)
        lower_red2 = np.array([170, 40, 40])
        upper_red2 = np.array([180, 255, 255])
        mask3 = cv2.inRange(hsv_blurred, lower_red2, upper_red2)

        mask = cv2.bitwise_or(mask1, cv2.bitwise_or(mask2, mask3))

    # Морфологическое "закрытие": закрашиваем мелкие дыры внутри листвы
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def transfer_color(src_img: np.ndarray, target_img: np.ndarray,
                   src_mask: np.ndarray, target_mask: np.ndarray) -> np.ndarray:
    """
    Реализация алгоритма переноса цвета Рейнхарда (Reinhard et al.) в пространстве Lab.
    Перенос осуществляется только в областях, заданных масками.
    """
    # 1. Конвертация BGR -> CIELAB
    # L - Lightness (яркость), a - Green-Red, b - Blue-Yellow
    s_lab = cv2.cvtColor(src_img, cv2.COLOR_BGR2LAB).astype("float32")
    t_lab = cv2.cvtColor(target_img, cv2.COLOR_BGR2LAB).astype("float32")

    # 2. Расчет статистики распределения цветов
    s_mean, s_std = get_stats(s_lab, src_mask)
    t_mean, t_std = get_stats(t_lab, target_mask)

    # 3. Линейная трансформация
    res_lab = s_lab.copy()
    mask_indices = src_mask > 0

    for i in range(3):
        # Scale = отношение стандартных отклонений (разброса цветов)
        # Добавляем epsilon (1e-5), чтобы избежать деления на ноль
        scale = t_std[i] / (s_std[i] + 1e-5)

        # Формула: New = (Old - Mean_Old) * Scale + Mean_New
        res_lab[mask_indices, i] = ((res_lab[mask_indices, i] - s_mean[i]) * scale) + t_mean[i]

    # 4. Клиппинг значений и возврат в BGR
    res_lab = np.clip(res_lab, 0, 255).astype("uint8")
    return cv2.cvtColor(res_lab, cv2.COLOR_LAB2BGR)


def soft_blend(original: np.ndarray, modified: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Мягкое смешивание (Alpha Blending) для устранения артефактов на границах маски.
    """
    # Размываем маску для создания градиента прозрачности на краях
    mask_float = mask.astype(float) / 255.0
    mask_blurred = cv2.GaussianBlur(mask_float, (7, 7), 0)

    # Расширяем до 3 каналов для матричного умножения
    mask_3ch = np.dstack([mask_blurred] * 3)

    # Линейная интерполяция: Result = Modified * alpha + Original * (1 - alpha)
    result = (modified.astype(float) * mask_3ch) + (original.astype(float) * (1.0 - mask_3ch))
    return result.astype("uint8")


def main():
    if len(sys.argv) < 2:
        f_autumn = "Photo1.jpg"  # Исходный файл (Осень)
        f_summer = "Photo2.jpg"  # Исходный файл (Лето)
    elif len(sys.argv) == 3:
        f_autumn = sys.argv[1]
        f_summer = sys.argv[2]
    else:
        print(f"Usage: {sys.argv[0]} [Autumn_file Summer_file]")
        sys.exit(1)

    if not os.path.exists(f_autumn) or not os.path.exists(f_summer):
        print(f"Ошибка: Файлы {f_autumn} и {f_summer} должны находиться в папке со скриптом.")
        sys.exit(1)

    print("[*] Загрузка изображений...")
    img_autumn = cv2.imread(f_autumn)
    img_summer = cv2.imread(f_summer)

    print("[*] Генерация семантических масок листвы...")
    mask_a = create_foliage_mask(img_autumn, 'autumn')
    mask_s = create_foliage_mask(img_summer, 'summer')

    # --- Сценарий 1: Осень -> Лето ---
    print("[*] Генерация Summer.jpg (превращаем осень в лето)...")
    # Лето ярче осени, повышаем гамму
    img_autumn_corr = adjust_gamma(img_autumn, GAMMA_SUMMER)
    # Переносим цветовую статистику с летнего фото на осеннее
    res_summer_raw = transfer_color(img_autumn_corr, img_summer, mask_a, mask_s)
    # Мягкое наложение
    final_summer = soft_blend(img_autumn, res_summer_raw, mask_a)
    cv2.imwrite("Summer.jpg", final_summer)

    # --- Сценарий 2: Лето -> Осень ---
    print("[*] Генерация Autumn.jpg (превращаем лето в осень)...")
    # Осень темнее/контрастнее лета, понижаем гамму
    img_summer_corr = adjust_gamma(img_summer, GAMMA_AUTUMN)
    # Переносим статистику с осеннего фото на летнее
    res_autumn_raw = transfer_color(img_summer_corr, img_autumn, mask_s, mask_a)
    # Мягкое наложение
    final_autumn = soft_blend(img_summer, res_autumn_raw, mask_s)
    cv2.imwrite("Autumn.jpg", final_autumn)

    print("[*] Готово! Результаты сохранены.")


if __name__ == "__main__":
    main()