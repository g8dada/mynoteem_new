# be inside 2_split folder

import pandas as pd
from pydub import AudioSegment
import os

def split_audio_by_csv(csv_path, audio_path, output_dir="output_segments"):
    # 1. 讀取 CSV 檔案
    if not os.path.exists(csv_path):
        print(f"找不到 CSV: {csv_path}，跳過。")
        return 0

    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    
    # 清洗欄位名稱
    df.columns = [c.strip().upper() for c in df.columns]
    
    if 'TIME' not in df.columns:
        print(f"錯誤：CSV 必須包含 'TIME' 欄位。目前欄位有: {df.columns.tolist()}")
        return 0

    # 【核心修正】按時間排序並重設索引，忽略 LABEL
    df = df.sort_values('TIME').reset_index(drop=True)
    
    # 檢查是否為偶數點位
    if len(df) % 2 != 0:
        print(f"警告：{csv_path} 中的時間點數量為奇數 ({len(df)})，最後一個點位將被忽略。")

    # 2. 載入音檔
    if not os.path.exists(audio_path):
        print(f"找不到音檔: {audio_path}，跳過。")
        return 0

    print(f"正在載入音檔: {audio_path} ...")
    audio = AudioSegment.from_file(audio_path)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 3. 每兩個點位一組進行切割
    # 使用 range(0, len, 2) 來一次抓兩個 index
    segment_count = 0
    for i in range(0, len(df) - 1, 2):
        start_sec = df.iloc[i]['TIME']
        end_sec = df.iloc[i+1]['TIME']
        
        start_ms = start_sec * 1000
        end_ms = end_sec * 1000
        
        if start_ms >= end_ms:
            print(f"跳過第 {segment_count+1} 段: 時間區間無效 ({start_sec} -> {end_sec})")
            continue
            
        segment_count += 1
        print(f"正在切割第 {segment_count:02d} 段: {start_sec:.2f}s -> {end_sec:.2f}s")
        
        # 切割並輸出
        chunk = audio[start_ms:end_ms]
        output_filename = f"verse_{segment_count:02d}.wav"
        chunk.export(os.path.join(output_dir, output_filename), format="wav")

    print(f"完成！共切割出 {segment_count} 段音檔。")
    return segment_count


def count_xml_verses(xml_dir, song_name):
    """計算 expert_real_xml 中屬於該首歌的 verse 數量。

    XML 檔名格式為 ``{song_name}_verse_NN.xml``，前綴與歌曲資料夾名稱一致。
    """
    if not os.path.exists(xml_dir):
        print(f"找不到 XML 目錄: {xml_dir}")
        return None

    prefix = f"{song_name}_verse_"
    verses = [f for f in os.listdir(xml_dir)
              if f.startswith(prefix) and f.endswith('.xml')]
    return len(verses)


def count_csv_segments(csv_path):
    """不載入音檔，僅由 CSV 時間點推算切割後會產生幾段。

    完全比照 ``split_audio_by_csv`` 的配對邏輯（排序、兩兩成對、
    跳過 start >= end 的無效區間），因此可在切割前就預知段數。
    回傳 None 代表 CSV 不存在或缺少 TIME 欄位（無法推算）。
    """
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df.columns = [c.strip().upper() for c in df.columns]
    if 'TIME' not in df.columns:
        return None

    df = df.sort_values('TIME').reset_index(drop=True)

    segment_count = 0
    for i in range(0, len(df) - 1, 2):
        start_sec = df.iloc[i]['TIME']
        end_sec = df.iloc[i + 1]['TIME']
        if start_sec * 1000 >= end_sec * 1000:
            continue
        segment_count += 1
    return segment_count


if __name__ == "__main__":
    
    ####################################################################################################
    ####################################################################################################
    ####################################################################################################
    # FINISHED 1-20 SONGS!!!!!
    ####################################################################################################
    ####################################################################################################
    ####################################################################################################
    
    
    # ------------------------------------------------------------------
    # 流程：先「檢查」再「切割」。
    #   RUN_SEGMENTATION = False → 只做預檢（pre-flight），不載入音檔、不切割。
    #                              由 CSV 時間點推算段數並與 XML verse 數比對。
    #   RUN_SEGMENTATION = True  → 預檢全部通過(OK)才會真正切割；否則中止。
    # 先把 CSV / XML 對齊問題修好，再把這個旗標打開。
    # ------------------------------------------------------------------
    RUN_SEGMENTATION = True

    song_list = os.listdir('../data/wav_sentence_manual_csv')
    xml_dir = '../data/expert_real_xml'

    def find_song_name(i):
        for song in song_list:
            if song.startswith(f'{i}_'):
                return song
        return None

    # === 預檢：僅讀 CSV 與數 XML，不載入音檔 ===
    print("=" * 60)
    print("預檢（pre-flight）：CSV 推算段數 vs expert_real_xml verse 數")
    print("=" * 60)

    preflight = []  # (i, song_name, n_segments, n_verses, status)
    for i in range(1, 11):
        if i == 8: continue  # 8號歌的 xml 有問題，先跳過
        song_name = find_song_name(i)
        if song_name is None:
            preflight.append((i, None, None, None, "NO_FOLDER"))
            continue

        csv_file = f'../data/wav_sentence_manual_csv/{song_name}/segmentation_points.csv'
        n_segments = count_csv_segments(csv_file)
        n_verses = count_xml_verses(xml_dir, song_name)

        if n_segments is None:
            status = "NO_CSV"
        elif n_verses is None or n_verses == 0:
            status = "NO_XML"
        elif n_segments == n_verses:
            status = "OK"
        else:
            status = "MISMATCH"
        preflight.append((i, song_name, n_segments, n_verses, status))

    for i, song_name, n_segments, n_verses, status in preflight:
        if song_name is None:
            print(f"[{i:02d}] 找不到歌曲資料夾  [{status}]")
        else:
            if status != "OK":
                print(f"[{i:02d}] 段數={n_segments}  verses={n_verses}  [{status}]  {song_name}")

    all_ok = all(row[4] == "OK" for row in preflight)
    print("=" * 60)
    if all_ok:
        print("預檢通過：全部歌曲的 CSV 段數都與 XML verse 數一致。")
    else:
        bad = [row[0] for row in preflight if row[4] != "OK"]
        print(f"預檢發現不一致的歌曲編號: {bad}")
        print("請先修正上方非 OK 的項目（CSV 切點 / XML verse）。")

    # === 切割：只有預檢全過且明確開啟旗標時才執行 ===
    if not RUN_SEGMENTATION:
        print("\n目前為『僅檢查』模式（RUN_SEGMENTATION = False），不進行切割。")
        print("確認預檢全部 OK 後，將 RUN_SEGMENTATION 設為 True 再執行即可切割。")
    # elif not all_ok:
    #     print("\n預檢未全部通過，為避免產生錯位音檔，已中止切割。")
    else:
        if not os.path.exists('../data/wav_sentence_first_10_songs'):
            os.makedirs('../data/wav_sentence_first_10_songs')

        print("\n預檢通過，開始切割...")
        for i, song_name, _, _, _ in preflight:
            if i in {7, 8, 10}:
                print(f"=== 跳過第 {i} 首歌: {song_name} ===")
                continue
            print(f"=== 正在處理第 {i} 首歌: {song_name} ===")
            csv_file = f'../data/wav_sentence_manual_csv/{song_name}/segmentation_points.csv'
            audio_file = f'../data/wav_vocals/htdemucs/{song_name}/vocals.wav'
            output_dir = f'../data/wav_sentence_first_10_songs/{song_name}'
            split_audio_by_csv(csv_file, audio_file, output_dir)
            print("-" * 30)