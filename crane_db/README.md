# Crane DB

Crane 전용 저장 계층입니다.

`storage.py`는 Supabase/Postgres의 `DATABASE_URL`이 있으면 DB를 사용하고, 없으면 로컬 JSON 파일 저장으로 fallback합니다.

저장 대상:

- 사용자와 세션
- 사용자 생성 시나리오
- human play
- explicit preference
- IRL prior / cross-validation / A-B report
- 향후 모델 메타데이터와 크레인 제원
