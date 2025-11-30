import pandas as pd
import re

class PLCErrorParser:
    def __init__(self, buffer_map_path, error_csv_path):
        self.buffer_address_map = self._parse_buffer_code(buffer_map_path)
        self.error_bit_map = self._parse_error_csv(error_csv_path)
        self.mapping_table = self._create_mapping_table()
        
        print(f"[Init] 매핑 완료: 총 {len(self.mapping_table)}개의 Word 주소에서 에러 플래그를 모니터링합니다.")

    def _parse_buffer_code(self, file_path):
        mapping = {}
        pattern = re.compile(r"ReadDataWord\('([A-Z])', (\d+).*?&wReadDataBuffer\[(\d+)\]")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            matches = pattern.findall(content)
            for region, address, buffer_idx in matches:
                key = f"{region}{int(address)}" 
                mapping[key] = int(buffer_idx)
        return mapping

    def find_header_row(self, file_path):
        """파일을 한 줄씩 읽어서 'WORD MAP'이 있는 줄 번호를 반환"""
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if "WORD MAP" in line:
                    return i
        return 0 # 못 찾으면 첫 줄로 가정

    def _parse_error_csv(self, file_path):
        # 1. 헤더 위치 자동 감지
        header_idx = self.find_header_row(file_path)
        print(f"   - [Debug] CSV 헤더 위치 감지됨: {header_idx + 1}번째 줄")

        # 2. CSV 읽기
        try:
            df = pd.read_csv(file_path, header=header_idx)
        except UnicodeDecodeError:
            print("   - [Info] UTF-8 디코딩 실패, CP949로 재시도합니다.")
            df = pd.read_csv(file_path, header=header_idx, encoding='cp949')

        # 3. 컬럼명 공백 제거
        df.columns = df.columns.str.strip()
        
        # 4. 데이터 전처리 (병합 셀 채우기)
        df['WORD MAP'] = df['WORD MAP'].ffill()
        
        error_map = {} 
        
        for _, row in df.iterrows():
            raw_addr = str(row['WORD MAP']).strip()
            
            # [수정된 부분] 주소 포맷 통일 및 오타(.) 처리
            if raw_addr.startswith('D'):
                try:
                    # 'D01005.' -> 'D01005' 로 점(.) 제거
                    raw_addr = raw_addr.replace('.', '')
                    addr_num = int(raw_addr[1:])
                    clean_addr = f"D{addr_num}"
                except ValueError:
                    # 숫자가 아닌 이상한 값이면 스킵
                    continue
            else:
                continue

            # 비트 위치 파싱
            raw_bit_map = str(row['bBIT MAP']).strip()
            if '.' in raw_bit_map:
                bit_str = raw_bit_map.split('.')[-1]
                try:
                    bit_pos = int(bit_str, 16) # 16진수 대응
                except ValueError:
                    continue
            else:
                continue
                
            var_name = row['변수명']
            
            if clean_addr not in error_map:
                error_map[clean_addr] = {}
            error_map[clean_addr][bit_pos] = var_name
            
        return error_map

    def _create_mapping_table(self):
        final_map = {}
        for addr, bit_info in self.error_bit_map.items():
            if addr in self.buffer_address_map:
                buff_idx = self.buffer_address_map[addr]
                final_map[buff_idx] = bit_info
        return final_map

    def get_mapping_table(self):
        return self.mapping_table

    def decode(self, buffer_data):
        active_errors = []
        error_vector_dict = {}

        for buff_idx, bit_map in self.mapping_table.items():
            if buff_idx >= len(buffer_data):
                continue
            word_value = int(buffer_data[buff_idx])
            for bit_pos, error_name in bit_map.items():
                is_on = (word_value >> bit_pos) & 1
                if is_on:
                    active_errors.append(error_name)
                error_vector_dict[error_name] = is_on
        return active_errors, error_vector_dict

# -----------------------------------------------------
# 테스트 실행 코드 (그대로 두거나 필요시 경로 수정)
# -----------------------------------------------------
if __name__ == "__main__":
    buffer_file = './data/hardcoded_v4.txt'
    error_file = './data/ERROR_FLAG.csv'

    try:
        parser = PLCErrorParser(buffer_file, error_file)
        
        print("\n--- Mapping Table Check (Top 3) ---")
        mapping = parser.get_mapping_table()
        for i, (k, v) in enumerate(mapping.items()):
            if i >= 3: break
            print(f"Buffer[{k}]: {v}")
            
    except Exception as e:
        print(f"\n[Error] 실행 중 오류 발생: {e}")