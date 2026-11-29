"""확장 A: 저장한 모델을 불러와 JSON으로 예측 결과를 반환하는 로컬 API."""
from pathlib import Path
import math
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

BASE = Path(__file__).resolve().parent
# 신뢰할 수 있는 이 프로젝트의 모델 파일만 로딩 (서버 시작 시 한 번)
bundle = joblib.load(BASE / 'model.joblib')
model = bundle['model']
app = FastAPI(title='카드 고객 이탈 예측 API', version='1.0')

@app.get('/')
def home():
    return FileResponse(BASE / 'index.html')

@app.get('/health')
def health():
    return {'status': 'ok', 'model': bundle['model_name']}

@app.get('/api/schema')
def schema():
    # 웹 입력 필드 및 익명 예시 (정답이나 고객번호는 제공하지 않음)
    return {'fields': bundle['fields'], 'samples': [{'name': s['name'], 'values': s['values']} for s in bundle['samples']],
            'model': bundle['model_name'], 'threshold': bundle['threshold']}

@app.post('/api/predict')
def predict(values: dict):
    # 1. 입력값 검사: 훈련 자료의 관측 범위와 범주 안에서만 시연
    clean = {}
    for field in bundle['fields']:
        col = field['name']
        if col not in values:
            raise HTTPException(422, f'{col}: 입력값이 없습니다.')
        value = values[col]
        if field['type'] == 'category':
            if value not in field['options']:
                raise HTTPException(422, f'{col}: 허용되지 않은 범주입니다.')
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise HTTPException(422, f'{col}: 유효한 숫자를 입력하세요.')
            if not field['min'] <= value <= field['max']:
                raise HTTPException(422, f"{col}: {field['min']}~{field['max']} 범위로 입력하세요.")
            if field['integer'] and value != int(value):
                raise HTTPException(422, f'{col}: 정수로 입력하세요.')
        clean[col] = value
    if clean['리볼빙 잔액'] > clean['신용 한도']:
        raise HTTPException(422, '리볼빙 잔액이 신용 한도를 초과했습니다.')
    X = pd.DataFrame([clean], columns=bundle['columns'])

    # 2. 노트북과 같은 파생변수 생성
    if bundle['feature'] == '파생':
        X['월평균 결제금액'] = X['총 결제 금액'] / 12
        X['월평균 결제횟수'] = X['총 결제 횟수'] / 12
        X['건당 평균 결제금액'] = X['총 결제 금액'] / X['총 결제 횟수'].replace(0, np.nan)
        X['비활성 비율'] = X['최근 12개월 비활성 개월 수'] / 12
        X['결제금액 감소 여부'] = (X['분기별 결제금액 변화율'] < 1).astype(int)
        X['결제횟수 감소 여부'] = (X['분기별 결제 횟수 변화율'] < 1).astype(int)
        X['리볼빙 잔액 비율'] = X['리볼빙 잔액'] / X['신용 한도'].replace(0, np.nan)
        X = X.drop(columns=['평균 사용 가능 신용한도'])

    # 3. 이미 학습한 모델로 추론만 수행 (재학습 없음)
    score = float(model.predict_proba(X)[0, 1])
    high = score >= bundle['threshold']
    annual = clean['총 결제 금액'] * bundle['fx']
    kind = '낮은 예측 점수'
    strategy = '기존 이용 상황 점검'
    card_name, benefit = None, None

    # 4. 예측 점수가 기준 이상일 때 노트북의 규칙 기반 유형 분류
    if high:
        if clean['최근 12개월 고객센터 연락 횟수'] >= bundle['high_contact']:
            kind, strategy = '고객 불만 가능형', '상담 및 불편 사항 확인'
        elif clean['총 결제 금액'] <= bundle['low_amt']:
            kind, strategy = '저이용 고객형', '연회비 부담 완화 검토'
        elif clean['분기별 결제 횟수 변화율'] < 1:
            kind, strategy = '이용빈도 감소형', '실적 부담 없는 상품 검토'
        elif clean['분기별 결제금액 변화율'] < 1:
            kind, strategy = '이용금액 감소형', '기본 혜택 중심 상품 검토'
        elif clean['최근 12개월 비활성 개월 수'] >= bundle['high_inactive']:
            kind, strategy = '비활성 고객형', '유지 의사 및 실적 부담 확인'
        else:
            kind, strategy = '기타 위험형', '이용 상황 확인'

        # 5. 상품 후보: 실제 금융 추천이 아닌 노트북과 동일한 가상 순혜택 비교
        products = bundle['products']
        candidates = products[products['기본혜택전월실적(원)'] <= annual/12].copy()
        if kind in ['저이용 고객형', '이용빈도 감소형', '비활성 고객형']:
            candidates = candidates[candidates['기본혜택전월실적(원)'] == 0].copy()
        if kind == '저이용 고객형':
            candidates = candidates[candidates['연회비(원)'] <= bundle['low_fee']].copy()
        if kind != '고객 불만 가능형' and not candidates.empty:
            candidates['예상 순혜택'] = annual*candidates['기본혜택률(%)']/100-candidates['연회비(원)']
            best = candidates.sort_values('예상 순혜택', ascending=False).iloc[0]
            if best['예상 순혜택'] > 0:
                card_name = str(best['카드명'])
                benefit = float(best['예상 순혜택'])
    return {'model': bundle['model_name'], 'score': score, 'high_risk': bool(high),
            'threshold': bundle['threshold'], 'type': kind, 'strategy': strategy,
            'card': card_name, 'benefit': benefit, 'monthly_krw': float(annual/12),
            'notice': '학술용 시뮬레이션. 보정되지 않은 예측 점수이며 실제 이탈 확률이나 카드 가입·혜택을 보장하지 않습니다.'}
