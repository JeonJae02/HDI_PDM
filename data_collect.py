import pandas as pd
from error_flag import PLCErrorParser # 방금 만든 모듈 불러오기

class PLCDataCollector:
    def __init__(self, buffer_file, error_csv_file):
        # 1. 기존 에러 파서 초기화
        self.parser = PLCErrorParser(buffer_file, error_csv_file)
        
        # 2. 버퍼 맵과 에러 맵 가져오기
        self.buffer_map = self.parser.get_mapping_table() # {buffer_idx: {bit: name}}
        self.address_map = self.parser.buffer_address_map # { 'D1009': 0, 'U322': 50 ... }
        
        # 3. "센서 데이터" (에러 플래그가 아닌 순수 값들) 식별하기
        # address_map에는 있는데, error_map(CSV)에는 없는 애들이 바로 센서값(U주소 등)입니다.
        self.sensor_indices = {} # { 'U322': 50, 'D350': 80 ... }
        self._identify_sensors()
        
    def _identify_sensors(self):
        """
        hardcoded.txt에는 있는데 ERROR_FLAG.csv에는 없는 주소를 
        '센서(Analog/Process Value)'로 분류합니다.
        """
        # 에러로 정의된 주소들 (D1349, D1009 등)
        error_addresses = set(self.parser.error_bit_map.keys())
        
        for addr_key, buff_idx in self.address_map.items():
            # 에러 주소 목록에 없으면 -> 센서 데이터로 간주
            if addr_key not in error_addresses:
                self.sensor_indices[addr_key] = buff_idx
                
        print(f"[Collector] 센서 데이터 식별 완료: {len(self.sensor_indices)}개 (U주소 및 기타 D주소)")

    def _to_signed_16bit(self, value):
        """
        [NEW] Unsigned 16bit 정수를 Signed 16bit로 변환
        0 ~ 32767  -> 그대로 (양수)
        32768 ~ 65535 -> -32768 ~ -1 (음수)
        """
        value = int(value)
        if value > 32767:
            value -= 65536
        return value

    def process_one_row(self, timestamp, buffer_list):
        """
        [핵심] PLC에서 받은 buffer_list(106개)를 넣으면
        학습에 쓸 수 있는 깔끔한 Dictionary 1개를 반환합니다.
        """
        row_data = {'Timestamp': timestamp}
        
        # 1. 센서 데이터 추출 (X features)
        for name, idx in self.sensor_indices.items():
            if idx < len(buffer_list):
                raw_val = buffer_list[idx]
                row_data[name] = self._to_signed_16bit(raw_val)
            else:
                row_data[name] = 0 # 버퍼 크기 오류 시 0 처리
        
        # 2. 에러 플래그 추출 (Y labels) -> 0/1 벡터
        # decode 함수가 (활성에러리스트, 전체벡터딕셔너리)를 반환하므로 두 번째 값 사용
        _, error_vector = self.parser.decode(buffer_list)
        
        # 딕셔너리 병합 (Sensor Data + Error Flags)
        row_data.update(error_vector)
        
        return row_data

# -----------------------------------------------------------
# 실행 예시 (main.py에서 사용한다고 가정)
# -----------------------------------------------------------
# =========================================================
# [Main Execution Block] CSV 파일 변환 모드
# =========================================================
if __name__ == "__main__":
    import time
    import os
    
    # --- [사용자 설정] 변환할 파일 경로 ---
    # 1. 원본 Raw 데이터 파일명 (MW값이 들어있는 CSV)
    INPUT_CSV_FILE = 'plc_data_v5(11300000).csv'
    
    # 2. 결과 저장할 파일명
    OUTPUT_CSV_FILE = 'trans_data_v5.csv'
    
    # 3. Timestamp 컬럼명 (없으면 None으로 설정하여 인덱스 사용)
    TIMESTAMP_COL = 'Timestamp' 
    
    # -------------------------------------
    
    # 경로 설정
    base_dir = 'data'
    buffer_path = os.path.join(base_dir, 'hardcoded_v4.txt')
    error_path = os.path.join(base_dir, 'ERROR_FLAG.csv')
    input_path = os.path.join(base_dir, INPUT_CSV_FILE)
    output_path = os.path.join(base_dir, OUTPUT_CSV_FILE)

    print(f">>> [Start] 데이터 변환기 시작")
    print(f"    - 입력: {INPUT_CSV_FILE}")
    print(f"    - 출력: {OUTPUT_CSV_FILE}")

    # 1. 수집기 초기화
    try:
        collector = PLCDataCollector(buffer_path, error_path)
        print("    - 매핑 테이블 로드 완료")
    except Exception as e:
        print(f"[Error] 매핑 파일 로드 실패: {e}")
        exit()

    # 2. Raw CSV 로드
    if not os.path.exists(input_path):
        print(f"[Error] 입력 파일을 찾을 수 없습니다: {input_path}")
        exit()
        
    df_raw = pd.read_csv(input_path)
    print(f"    - Raw 데이터 로드 완료: {len(df_raw)}행")

    # Timestamp 처리
    if TIMESTAMP_COL in df_raw.columns:
        timestamps = df_raw[TIMESTAMP_COL]
        data_df = df_raw.drop(columns=[TIMESTAMP_COL])
    else:
        print("    - [Info] Timestamp 컬럼이 없어 인덱스를 사용합니다.")
        timestamps = df_raw.index
        data_df = df_raw

    # 3. 데이터 변환 (Loop)
    processed_results = []
    start_time = time.time()
    
    print("    - 변환 처리 중...", end="", flush=True)
    
    for i, (idx, row) in enumerate(data_df.iterrows()):
        # Raw 값들을 리스트로 추출
        buffer_list = row.values.tolist()
        ts = timestamps.iloc[i] if hasattr(timestamps, 'iloc') else timestamps[i]
        
        # [핵심] process_one_row 호출 (매핑 + Signed + 비트파싱)
        clean_row = collector.process_one_row(ts, buffer_list)
        processed_results.append(clean_row)
        
        # 진행률 표시 (5000개마다)
        if (i+1) % 5000 == 0:
            print(f".", end="", flush=True)

    print(" 완료!")

    # 4. 결과 저장
    df_final = pd.DataFrame(processed_results)
    df_final.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    elapsed = time.time() - start_time
    print(f">>> [Success] 변환 끝! ({elapsed:.2f}초 소요)")
    print(f"    - 저장된 파일: {OUTPUT_CSV_FILE}")
    print(f"    - 변환된 컬럼 수: {len(df_final.columns)}")
    print(f"    - 컬럼 예시: {df_final.columns.tolist()[:5]} ...")