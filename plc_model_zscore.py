import pandas as pd
import numpy as np
import os
from data_collect import PLCDataCollector

class PLCAnomalyDetector:
    def __init__(self, buffer_file, error_csv_file, baseline_csv_file):
        # 1. 수집기 연결 (매핑 및 Signed 변환 담당)
        self.collector = PLCDataCollector(buffer_file, error_csv_file)
        
        # 2. Baseline 로드
        if not os.path.exists(baseline_csv_file):
            raise FileNotFoundError(f"기준값 파일이 없습니다: {baseline_csv_file}")
            
        self.baseline_df = pd.read_csv(baseline_csv_file, index_col=0)
        # 표준편차 0 방지 (나누기 0 에러 방지용)
        self.baseline_df['std'] = self.baseline_df['std'].replace(0, 1)
        
        print(f"[Model] 초기화 완료. (기준 센서 {len(self.baseline_df)}개)")

    def diagnose(self, timestamp, buffer_list):
        """
        [단일 진단] Raw Buffer List -> process_one_row 변환 -> 진단
        """
        # [핵심] 여기서 무조건 process_one_row를 통과합니다.
        # (Raw 값 -> Signed 변환 + U주소 매핑 + 에러 비트 파싱)
        current_data = self.collector.process_one_row(timestamp, buffer_list)
        
        diagnosis_report = {
            'timestamp': timestamp,
            'active_errors': [],
            'anomalies': [],
            'root_cause': None,
            'root_cause_score': 0.0
        }
        
        # 1. 에러 플래그 확인 (센서 키가 아닌 것은 모두 에러 플래그)
        sensor_keys = self.collector.sensor_indices.keys()
        for k, v in current_data.items():
            if k not in sensor_keys and k != 'Timestamp':
                if str(k).endswith('_CHK_OK'):
                    if v == 0: # 0이면 꺼진 것(비정상)
                        diagnosis_report['active_errors'].append(k)
                        
                # [Logic B] 일반 에러 플래그 -> 1이 에러, 0이 정상
                else:
                    if v == 1: # 1이면 켜진 것(에러)
                        diagnosis_report['active_errors'].append(k)
        
        # 2. Z-Score 분석 (IDLE Baseline과 비교)
        z_scores = {}
        for sensor_name in self.baseline_df.index:
            if sensor_name not in current_data:
                continue
            
            curr_val = current_data[sensor_name]
            base_mean = self.baseline_df.loc[sensor_name, 'mean']
            base_std = self.baseline_df.loc[sensor_name, 'std']
            
            # Z-Score 공식: (현재값 - 평균) / 표준편차
            z_score = (curr_val - base_mean) / base_std
            z_scores[sensor_name] = abs(z_score)
            
            # 3시그마 이상이면 이상 징후로 기록
            if abs(z_score) > 3:
                diagnosis_report['anomalies'].append({
                    'sensor': sensor_name,
                    'current': curr_val,
                    'z_score': round(z_score, 2)
                })
        
        # 3. Root Cause 도출 (가장 Z-Score가 큰 센서)
        if z_scores:
            max_sensor = max(z_scores, key=z_scores.get)
            diagnosis_report['root_cause'] = max_sensor
            diagnosis_report['root_cause_score'] = round(z_scores[max_sensor], 2)
            
        return diagnosis_report

    def diagnose_batch_csv(self, csv_path, timestamp_col='Timestamp'):
        """
        [일괄 진단] Raw CSV(MW값들) -> List 변환 -> diagnose(내부에서 process_one_row 호출)
        """
        print(f"\n>>> [Batch] Raw CSV 파일 로드: {csv_path}")
        try:
            df = pd.read_csv(csv_path)
            
            # 1. Timestamp 처리
            if timestamp_col in df.columns:
                df[timestamp_col] = pd.to_datetime(df[timestamp_col])
            else:
                print(f"   [Warning] '{timestamp_col}' 컬럼 없음. 인덱스를 시간으로 사용합니다.")
                df[timestamp_col] = df.index

        except Exception as e:
            print(f"[Error] 파일 읽기 실패: {e}")
            return None

        results = []
        
        # 2. 데이터 컬럼만 추출 (Timestamp 제외한 나머지를 Raw Buffer로 간주)
        # CSV 컬럼 순서가 MW100, MW101... 순서대로 저장되어 있다고 가정
        data_cols = [c for c in df.columns if c != timestamp_col]
        
        total_rows = len(df)
        print(f">>> [Batch] 총 {total_rows}개 데이터에 대해 변환 및 진단을 시작합니다.")

        # 3. 한 줄씩 순회하며 진단
        for i, row in df.iterrows():
            ts = row[timestamp_col]
            
            # [중요] CSV의 한 줄을 그대로 리스트로 뽑아냅니다. (Raw Buffer List)
            # 이 리스트가 diagnose() -> process_one_row()로 들어가서 변환됩니다.
            buffer_data = row[data_cols].values.tolist()
            
            # 진단 수행
            try:
                report = self.diagnose(ts, buffer_data)
                
                # 결과 정리 (플랫한 딕셔너리)
                flat_res = {
                    'Timestamp': report['timestamp'],
                    'Error_Count': len(report['active_errors']),
                    'Active_Errors': ", ".join(report['active_errors']), 
                    'Root_Cause_Sensor': report['root_cause'],
                    'Root_Cause_ZScore': report['root_cause_score'],
                    'Anomaly_Details': str(report['anomalies']) 
                }
                results.append(flat_res)
                
            except Exception as e:
                print(f"   - [Error] {i}번째 행 처리 중 오류: {e}")
                continue
            
            if (i+1) % 1000 == 0:
                print(f"   - {i+1}/{total_rows} 처리 완료...")

        print(f">>> [Batch] 모든 데이터 변환 및 진단 완료!")
        return pd.DataFrame(results)

# =========================================================
# 테스트용 실행 코드
# =========================================================
if __name__ == "__main__":
    base_dir = 'data'
    
    # 모델 로드 (경로는 본인 환경에 맞게 수정)
    model = PLCAnomalyDetector(
        os.path.join(base_dir, 'hardcoded_v4.txt'), 
        os.path.join(base_dir, 'ERROR_FLAG.csv'), 
        os.path.join(base_dir, 'idle_baseline_stats.csv')
    )
    
    # Raw Data가 들어있는 CSV 파일 (컬럼이 MW100, MW101... 등으로 된 파일)
    test_csv_path = os.path.join(base_dir, 'plc_data_v3(11290700).csv') 
    
    if os.path.exists(test_csv_path):
        result_df = model.diagnose_batch_csv(test_csv_path)
        
        # 결과 저장
        result_df.to_csv('final_diagnosis_report.csv', index=False, encoding='utf-8-sig')
        print("\n결과가 'final_diagnosis_report.csv'로 저장되었습니다.")
        
        # 에러가 있는 부분만 미리보기
        errors = result_df[result_df['Error_Count'] > 0]
        if not errors.empty:
            print("\n[에러 발생 구간 미리보기]")
            print(errors[['Timestamp', 'Active_Errors', 'Root_Cause_Sensor']].head())
    else:
        print(f"테스트 파일({test_csv_path})을 찾을 수 없습니다.")