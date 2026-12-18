# 📈 AI 주식 가격 전망 앱 (PC 웹 + 안드로이드 자동 업데이트 PWA)

한·미 **M2 통화량**, **한국 월간 수출액·무역수지**, **원/달러 환율**, **필라델피아 반도체지수(SOX)**, **VIX**, **미 국채 10년물 금리**를 함께 학습하는 앙상블 주식 가격 전망 앱입니다.

---

## 📱 안드로이드(갤럭시)에 자동 업데이트 앱으로 설치하는 방법

### 1단계: 무료 클라우드(Render)에 올리기 (자동 업데이트 활성화)
1. 이 폴더를 본인 **GitHub 저장소**에 업로드합니다.
2. [Render.com](https://render.com)에 무료 가입 → **New + → Blueprint** 선택 → 방금 올린 GitHub 저장소 연결 (`render.yaml` 자동 인식) → **Apply** 클릭.
3. 약 3~5분 후 `https://ai-stock-forecast-pwa.onrender.com` 같은 **고유 HTTPS 주소**가 생성됩니다.
4. 이후 코드를 수정해 GitHub에 올리면 Render가 자동 배포하고, 휴대폰 앱도 **스토어 심사 없이 자동 업데이트**됩니다.

### 2단계: 갤럭시(안드로이드) 홈 화면에 앱 설치
1. 갤럭시 **Chrome** 브라우저에서 위에서 생성된 HTTPS 주소에 접속합니다.
2. 상단에 뜨는 **`📲 앱 설치`** 버튼(또는 Chrome 우측 상단 `⋮` 메뉴 → **앱 설치 / 홈 화면에 추가**)을 누릅니다.
3. 바탕화면에 **AI 주가전망** 아이콘이 생성되며, 일반 앱처럼 전체화면으로 실행되고 열 때마다 최신 주가·통화량·수출 데이터가 자동 갱신됩니다.

---

## 💻 PC에서 바로 실행해 보기
- **모바일 PWA 버전 (권장)**: [run_mobile_pwa.bat](run_mobile_pwa.bat) 더블클릭 → `http://localhost:8000`
- **PC 대시보드(Streamlit) 버전**: [run_app.bat](run_app.bat) 더블클릭 → `http://localhost:8501`

---

## 프로젝트 구조
- `api_server.py`: FastAPI 백엔드 API + PWA 정적 파일 서버
- `pwa/`: 안드로이드 설치형 PWA 프론트엔드 (`index.html`, `styles.css`, `app.js`, `manifest.json`, `sw.js`, `icons/`)
- `app.py`: PC용 Streamlit 대시보드
- `src/data_loader.py`: 주가, 환율, SOX, FRED/ECOS 통화량(M2)·한국 수출 데이터 수집기
- `src/features.py`: 기술적 지표 및 발표 시차(Lag) 반영 거시/수출 피처 41개 생성
- `src/model.py`: LightGBM + HistGradientBoosting 앙상블 예측 및 워크포워드 백테스팅
- `render.yaml` / `Dockerfile`: 클라우드 원클릭 자동 배포 설정
