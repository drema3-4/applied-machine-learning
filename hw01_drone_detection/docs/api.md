# Справка по коду

Начните с `run_experiment`, чтобы проследить один запуск. Связи между модулями показаны на [схеме проекта](ARCHITECTURE.md).

## Цикл обучения

::: hw1.experiment.create_run

::: hw1.experiment.run_experiment

::: hw1.calibration.calibrate_threshold

## Полная серия

::: hw1.full.run_full

## Локальная серия

::: hw1.smoke.prepare_subset

::: hw1.smoke.smoke

## Подготовка DUT Detection

::: hw1.prepare
    options:
      members:
        - Record
        - iter_pairs
        - parse_voc
        - resolve_duplicates
        - split_train
        - prepare_dataset

## Батчи и координаты

::: hw1.batches
    options:
      members:
        - Geometry
        - Target
        - Sample
        - Batch
        - DetectionDataset
        - BatchLoader
        - resize_and_pad
        - restore_boxes
        - collate_samples
        - build_loader

## Аугментация

::: hw1.augment
    options:
      members:
        - build_transform
        - transform_sample

## Детекторы

::: hw1.models.Detector

::: hw1.models.build_detector

::: hw1.models.Prediction

::: hw1.models.yolo.YoloDetector

::: hw1.models.yolo.pack_targets

::: hw1.models.faster.FasterDetector

::: hw1.models.faster.pack_targets

::: hw1.check_models.check_models

## Расписание и шаг обучения

::: hw1.config.Stage

::: hw1.config.build_stages

::: hw1.train.TrainState

::: hw1.train.start_training

::: hw1.train.apply_stage

::: hw1.train.train_step

::: hw1.check_stages.check_stages

## Как учитель размечает кадры

::: hw1.pseudo.Policy

::: hw1.pseudo.select_predictions

::: hw1.pseudo.generate_pseudo

::: hw1.pseudo.verify_manifest

::: hw1.check_pseudo.check_pseudo

## Контрольные точки

::: hw1.results.RunState

::: hw1.results.append_metrics

::: hw1.results.save_checkpoint

::: hw1.results.restore_checkpoint

::: hw1.results.record_validation

::: hw1.check_restart.check_restart

::: hw1.check_restart.resume_series

## Оценка и отчёт

::: hw1.metrics.Policy

::: hw1.metrics.evaluate

::: hw1.metrics.count_matches

::: hw1.metrics.audit_pseudo

::: hw1.metrics.evaluate_loader

::: hw1.results.validate_run

::: hw1.results.evaluate_best

::: hw1.report.collect

::: hw1.report.write_summary

::: hw1.report.build_report

::: hw1.plots.plot_comparison

::: hw1.plots.plot_learning

::: hw1.check_report.demo_series

## Запись файлов серии

::: hw1.storage.series_lock

::: hw1.storage.write_json
