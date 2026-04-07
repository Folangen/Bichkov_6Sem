import os
import random
import imageio.v2 as imageio
import imgaug as ia
import imgaug.augmenters as iaa
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ========================== НАСТРОЙКИ ==========================
INPUT_DIR = 'input_images'        # папка с исходными изображениями
OUTPUT_DIR = 'output_augmented'   # папка для результатов
# ================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Фиксируем seed для воспроизводимости случайных параметров
ia.seed(42)
random.seed(42)

# Функция загрузки всех изображений из папки
def load_images_from_folder(folder):
    images = []
    filenames = []
    supported_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    for file in os.listdir(folder):
        if file.lower().endswith(supported_ext):
            path = os.path.join(folder, file)
            try:
                img = imageio.imread(path)
                # Приводим к RGB
                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)
                elif img.shape[2] == 4:
                    img = img[:, :, :3]
                images.append(img)
                filenames.append(os.path.splitext(file)[0])  # имя без расширения
                print(f"Загружено: {file}")
            except Exception as e:
                print(f"Ошибка загрузки {file}: {e}")
    return images, filenames

# Загружаем изображения
images, filenames = load_images_from_folder(INPUT_DIR)

if len(images) == 0:
    print("Нет изображений для обработки. Поместите изображения в папку 'input_images'.")
    exit(1)

print(f"Всего изображений: {len(images)}")

# Функция сохранения результата
def save_augmented(img, original_name, aug_type):
    out_path = os.path.join(OUTPUT_DIR, f"{original_name}_{aug_type}.png")
    imageio.imwrite(out_path, img)
    print(f"Сохранено: {out_path}")

# Обработка каждого изображения
for idx, (img, name) in enumerate(zip(images, filenames)):
    print(f"\nОбработка изображения {idx+1}: {name}")

    # ------------------------------------------------------------------
    # 1. Поворот (случайный угол от 20 до 45)
    rot_angle = random.uniform(20, 45)
    rot_aug = iaa.Affine(rotate=rot_angle)
    rot_img = rot_aug(image=img)
    save_augmented(rot_img, name, f'rotate_{rot_angle:.1f}')

    # 2. Перемещение (фиксированное: 20% вправо, 15% вниз)
    trans_aug = iaa.Affine(translate_percent={"x": 0.2, "y": 0.15})
    trans_img = trans_aug(image=img)
    save_augmented(trans_img, name, 'translate')

    # 3. Масштабирование (случайный коэффициент от 0.5 до 0.9)
    scale_val = random.uniform(0.5, 0.9)
    scale_aug = iaa.Affine(scale=scale_val)
    scale_img = scale_aug(image=img)
    save_augmented(scale_img, name, f'scale_{scale_val:.2f}')

    # 4. Сдвиг (фиксированный наклон 30°)
    shear_aug = iaa.Affine(shear=30)
    shear_img = shear_aug(image=img)
    save_augmented(shear_img, name, 'shear')

    # 5. Отражение по горизонтали
    fliplr_aug = iaa.Fliplr(p=1.0)
    fliplr_img = fliplr_aug(image=img)
    save_augmented(fliplr_img, name, 'fliplr')

    # 6. Отражение по вертикали
    flipud_aug = iaa.Flipud(p=1.0)
    flipud_img = flipud_aug(image=img)
    save_augmented(flipud_img, name, 'flipud')

    # 7. Случайное кодирование (JPEG с качеством 10)
    jpeg_aug = iaa.JpegCompression(compression=10)
    jpeg_img = jpeg_aug(image=img)
    save_augmented(jpeg_img, name, 'jpeg')

    # 8. Изменение цвета (сильное)
    color_aug = iaa.Sequential([
        iaa.AddToHueAndSaturation((-50, 50)),  # случайный сдвиг оттенка (seed фиксирован)
        iaa.Multiply(1.5),                      # увеличение яркости
        iaa.LinearContrast(1.5)                 # увеличение контраста
    ])
    color_img = color_aug(image=img)
    save_augmented(color_img, name, 'color')

    # 9. Наложение искажений (шум + эластичность)
    distort_aug = iaa.Sequential([
        iaa.AdditiveGaussianNoise(scale=50),
        iaa.ElasticTransformation(alpha=100, sigma=10)
    ])
    distort_img = distort_aug(image=img)
    save_augmented(distort_img, name, 'distortion')

    # 10. Комбинированная аугментация (одна) со случайными параметрами
    comb_rot = random.uniform(20, 45)
    comb_scale = random.uniform(0.5, 0.9)
    combined_aug = iaa.Sequential([
        iaa.Fliplr(0.5),                                   # горизонтальное отражение с вероятностью 50%
        iaa.Affine(
            rotate=comb_rot,
            translate_percent={"x": 0.1, "y": 0.1},
            scale=comb_scale,
            shear=10
        ),
        iaa.JpegCompression(compression=30),
        iaa.AddToHueAndSaturation(40),
        iaa.Multiply(1.3),
        iaa.AdditiveGaussianNoise(scale=20),
        iaa.ElasticTransformation(alpha=30, sigma=5)
    ])
    combined_img = combined_aug(image=img)
    save_augmented(combined_img, name, f'combined_rot{comb_rot:.1f}_scale{comb_scale:.2f}')

print("\nОбработка завершена. Результаты в папке:", OUTPUT_DIR)
