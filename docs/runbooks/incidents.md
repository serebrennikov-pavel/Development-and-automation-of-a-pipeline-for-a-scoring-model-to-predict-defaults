# Runbook реагирования на инциденты

## ServiceDown

Симптом: алерт CreditScoringServiceDown, Prometheus не видит target.

Действия:

1. Я проверяю `kubectl get pods -n credit-scoring`, `kubectl describe pod` и `kubectl logs --tail=200 deployment/backend -n credit-scoring`.
2. Я проверяю /health через port-forward и наличие секрета backend-secrets.
3. Если проблема появилась после деплоя, я выполняю kubectl rollout undo deployment/backend -n credit-scoring.
4. Я фиксирую причину в инциденте и добавляю тест или проверку.

## HighErrorRate

Симптом: доля ответов 5xx выше 5% за 5 минут.

1. Я смотрю логи Loki по запросу `{job="credit-scoring-api"} | json | level="ERROR"`.
2. Я проверяю /model-info и наличие файлов модели и препроцессора.
3. Я откатываю последний релиз при подтверждённой регрессии и перезапускаю rollout.
4. Я проверяю, не было ли сломано A/B или shadow-конфигурацией.

## HighLatency

Симптом: p99 HTTP выше 1 секунды или p95 инференса выше 0.5 секунды.

1. Я смотрю панель Credit Scoring: API Overview и графики CPU, памяти, HPA.
2. Я проверяю, не вырос ли размер батча и не упал ли CPU-лимит ниже 1 ядра.
3. Я проверяю метрики ONNX и выбираю FP32 вместо INT8 при деградации задержки или наоборот.
4. При росте трафика я проверяю работу HPA и увеличиваю maxReplicas либо ресурсные лимиты.

## PodCrashLoop

1. Я читаю `kubectl logs --previous` и `kubectl describe pod`.
2. Я проверяю наличие ONNX-файла, preprocessor и прав доступа non-root пользователю.
3. Я откатываю Deployment на предыдущую ревизию, если регрессия связана с образом.

## HighMemory

1. Я проверяю `container_memory_working_set_bytes` и лимит пода.
2. Я исключаю утечку через повторный прогон нагрузочного теста Locust.
3. Я повышаю лимит или повторно собираю образ, если выросла зависимость или модель.

## ModelDrift

Симптом: CreditScoringModelDriftDetected или CreditScoringFeaturePsiHigh.

1. Я открываю reports/drift/evidently_report.html и latest_summary.json.
2. Я проверяю, какие признаки дрейфуют, и сравниваю распределения с эталоном.
3. Я запускаю DAG credit_scoring_retrain или локальный pipeline с --force.
4. Я проверяю отчёт переобучения и продвигаю кандидата только при выполнении promotion-правил.
5. Я наблюдаю canary-версию и при стабилизации переключаю трафик.

## ModelPerformanceDecay

Симптом: метрики модели на отложенных метках упали ниже порога.

1. Я проверяю performance_decay_report.json и динамику ROC-AUC и F1 по батчам.
2. Я проверяю качество и полноту меток, чтобы отличить реальную деградацию от задержки разметки.
3. Я запускаю переобучение и сравниваю кандидата с чемпионом.
4. Я откатываю модель на предыдущую версию, если деградация продолжается после релиза.

## Shadow и A/B

1. Я проверяю метрики credit_scoring_shadow_probability_diff и credit_scoring_ab_requests.
2. Если shadow-расхождения стабильно малы, я готовлю canary.
3. При росте ошибок на варианте B я сбрасываю вес AB_WEIGHT_B в 0 или перевожу трафик на A.
