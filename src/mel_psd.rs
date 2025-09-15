use std::f32::consts::PI;
use std::{collections::HashMap, fmt::Display};

use rustfft::{FftPlanner, num_complex::Complex};

/// パラメータ構造体
#[derive(Debug, Clone)]
pub struct FingerprintParams {
    /// 単一のラインキーを評価するために使用されるオーディオチャンクの時間長（秒）
    pub l_sigma: f32,
    /// FFTの解像度
    pub m_fft: usize,
    /// ラインキーを構成するビット数（メルフィルタの数）
    pub b_bits: usize,
    /// Welch法で使用されるピリオドグラムの数
    pub k_periodograms: usize,
    /// オーディオ信号から各ラインキーを抽出するための時間ステップ（秒）
    pub tau: f32,
    /// 閾値計算のマージン値
    pub margin: f32,
    /// フィンガープリントのサイズ（ラインキーの数）
    pub n_f: usize,
    /// サンプリングレート
    pub sample_rate: f32,
}

impl Default for FingerprintParams {
    fn default() -> Self {
        Self {
            l_sigma: 0.15,
            m_fft: 512,
            b_bits: 32,
            k_periodograms: 4,
            tau: 0.05,
            margin: 1.0,
            n_f: 20,
            sample_rate: 44100.0,
        }
    }
}

/// ラインキー（Bビットのバイナリ文字列）
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct LineKey {
    bits: Vec<bool>,
}

impl Display for LineKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bit_string: String = self
            .bits
            .iter()
            .map(|&b| if b { '1' } else { '0' })
            .collect();
        write!(f, "{}", bit_string)
    }
}

impl LineKey {
    pub fn new(bits: Vec<bool>) -> Self {
        Self { bits }
    }

    /// ハミング距離を計算
    pub fn hamming_distance(&self, other: &LineKey) -> usize {
        self.bits
            .iter()
            .zip(other.bits.iter())
            .filter(|(a, b)| a != b)
            .count()
    }
}

/// フィンガープリント
#[derive(Clone)]
pub struct Fingerprint {
    pub line_keys: Vec<LineKey>,
}

impl Display for Fingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let keys: Vec<String> = self.line_keys.iter().map(|k| k.to_string()).collect();
        write!(f, "[{}]", keys.join(", "))
    }
}

/// 楽曲データベースエントリ
#[derive(Debug, Clone)]
pub struct SongEntry {
    pub id: usize,
    pub position: f32,
}

/// 楽曲認識システム
pub struct MusicRecognitionSystem {
    params: FingerprintParams,
    /// ラインキーのデータベース
    line_key_db: HashMap<LineKey, Vec<SongEntry>>,
    /// 楽曲のメタデータ
    songs: Vec<String>,
}

impl MusicRecognitionSystem {
    pub fn new(params: FingerprintParams) -> Self {
        assert!(
            params.b_bits.is_multiple_of(8),
            "b_bits must be a multiple of 8"
        );
        assert!(
            params.m_fft.is_power_of_two(),
            "m_fft must be a power of two"
        );
        assert!(
            params.m_fft >= 16 * params.b_bits,
            "m_fft must be at least 16 times b_bits"
        );
        Self {
            params,
            line_key_db: HashMap::new(),
            songs: Vec::new(),
        }
    }

    /// 楽曲を追加
    pub fn add_song(&mut self, song_name: String, audio_data: &[f32]) {
        let song_id = self.songs.len();
        self.songs.push(song_name);

        let fingerprint = self.generate_fingerprint(audio_data);

        println!(
            "生成されたフィンガープリントのラインキー数: {}",
            fingerprint.line_keys.len()
        );

        // データベースにラインキーを追加
        for (i, line_key) in fingerprint.line_keys.iter().enumerate() {
            let position = i as f32 * self.params.tau;
            let entry = SongEntry {
                id: song_id,
                position,
            };

            self.line_key_db
                .entry(line_key.clone())
                .or_insert_with(Vec::new)
                .push(entry);
        }
    }

    /// フィンガープリントを生成
    pub fn generate_fingerprint(&self, audio_data: &[f32]) -> Fingerprint {
        let mut line_keys = Vec::new();
        let samples_per_key = (self.params.l_sigma * self.params.sample_rate) as usize;
        let step_samples = (self.params.tau * self.params.sample_rate) as usize;

        let mut position = 0;
        while position + samples_per_key <= audio_data.len() && line_keys.len() < self.params.n_f {
            let window = &audio_data[position..position + samples_per_key];
            let line_key = self.generate_line_key(window);
            line_keys.push(line_key);
            position += step_samples;
        }

        Fingerprint { line_keys }
    }

    /// 単一のラインキーを生成
    fn generate_line_key(&self, audio_window: &[f32]) -> LineKey {
        // Welch法によるパワースペクトル密度推定
        let psd = self.welch_psd(audio_window);

        // メルフィルタバンクを適用
        let mel_energies = self.apply_mel_filterbank(&psd);

        // dBに変換
        let mel_db: Vec<f32> = mel_energies
            .iter()
            .map(|&x| 10.0 * (x + 1e-10).log10())
            .collect();

        // 適応的閾値を計算
        let threshold = self.compute_adaptive_threshold(&mel_db);

        // バイナリシーケンスを生成
        let bits: Vec<bool> = mel_db
            .iter()
            .zip(threshold.iter())
            .map(|(val, thr)| val > thr)
            .collect();

        LineKey::new(bits)
    }

    /// Welch法によるPSD推定
    fn welch_psd(&self, audio_window: &[f32]) -> Vec<f32> {
        let sub_window_size = audio_window.len() / self.params.k_periodograms;
        let mut accumulated_psd = vec![0.0; self.params.m_fft / 2];

        for k in 0..self.params.k_periodograms {
            let start = k * sub_window_size;
            let end = start + sub_window_size;

            if end > audio_window.len() {
                break;
            }

            let sub_window = &audio_window[start..end];
            let periodogram = self.compute_periodogram(sub_window);

            for i in 0..accumulated_psd.len() {
                accumulated_psd[i] += periodogram[i];
            }
        }

        accumulated_psd
    }

    /// ピリオドグラムを計算
    fn compute_periodogram(&self, window: &[f32]) -> Vec<f32> {
        // ハミング窓を適用
        let windowed: Vec<f32> = window
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let hamming = 0.54 - 0.46 * (2.0 * PI * i as f32 / (window.len() - 1) as f32).cos();
                x * hamming
            })
            .collect();

        // FFTを実行
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(self.params.m_fft);

        let mut buffer: Vec<Complex<f32>> =
            windowed.iter().map(|&x| Complex::new(x, 0.0)).collect();

        // ゼロパディング
        buffer.resize(self.params.m_fft, Complex::new(0.0, 0.0));

        fft.process(&mut buffer);

        // パワースペクトルを計算（片側のみ）
        buffer[..self.params.m_fft / 2]
            .iter()
            .map(|c| c.norm_sqr())
            .collect()
    }

    /// メルフィルタバンクを適用
    fn apply_mel_filterbank(&self, psd: &Vec<f32>) -> Vec<f32> {
        let mut mel_energies = vec![0.0; self.params.b_bits];
        let nyquist = self.params.sample_rate / 2.0;

        // メル周波数スケールのフィルタバンクを構築
        let mel_filters = self.create_mel_filterbank(psd.len(), nyquist);

        // 各フィルタのエネルギーを計算
        for (filter_idx, filter) in mel_filters.iter().enumerate() {
            if filter_idx >= self.params.b_bits {
                break;
            }

            let energy: f32 = psd.iter().zip(filter.iter()).map(|(p, f)| p * f).sum();

            mel_energies[filter_idx] = energy;
        }

        mel_energies
    }

    /// メルフィルタバンクを作成
    fn create_mel_filterbank(&self, fft_size: usize, nyquist: f32) -> Vec<Vec<f32>> {
        let n_filters = self.params.b_bits;
        let mut filterbank = vec![vec![0.0; fft_size]; n_filters];

        // 周波数をメルスケールに変換
        let hz_to_mel = |hz: f32| -> f32 { 2595.0 * (1.0 + hz / 700.0).log10() };

        let mel_to_hz = |mel: f32| -> f32 { 700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0) };

        let mel_min = hz_to_mel(0.0);
        let mel_max = hz_to_mel(nyquist);

        // メルスケール上で等間隔にフィルタの中心周波数を配置
        let mel_points: Vec<f32> = (0..=n_filters + 1)
            .map(|i| mel_min + i as f32 * (mel_max - mel_min) / (n_filters + 1) as f32)
            .collect();

        let hz_points: Vec<f32> = mel_points.iter().map(|&mel| mel_to_hz(mel)).collect();

        // 各フィルタを構築
        for filter_idx in 0..n_filters {
            let left = hz_points[filter_idx];
            let center = hz_points[filter_idx + 1];
            let right = hz_points[filter_idx + 2];

            for bin_idx in 0..fft_size {
                let freq = bin_idx as f32 * nyquist / fft_size as f32;

                if freq >= left && freq <= center {
                    filterbank[filter_idx][bin_idx] = (freq - left) / (center - left);
                } else if freq > center && freq <= right {
                    filterbank[filter_idx][bin_idx] = (right - freq) / (right - center);
                }
            }
        }

        filterbank
    }

    /// 適応的閾値を計算（指数関数フィッティング）
    fn compute_adaptive_threshold(&self, mel_db: &[f32]) -> Vec<f32> {
        // 簡略化された最小二乗法による指数関数フィッティング
        // y = a * exp(b * x)
        let n = mel_db.len();

        // 対数変換して線形回帰
        let ln_y: Vec<f32> = mel_db.iter().map(|&y| (y.abs() + 1.0).ln()).collect();

        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();

        // 線形回帰係数を計算
        let x_mean = x.iter().sum::<f32>() / n as f32;
        let ln_y_mean = ln_y.iter().sum::<f32>() / n as f32;

        let mut numerator = 0.0;
        let mut denominator = 0.0;

        for i in 0..n {
            numerator += (x[i] - x_mean) * (ln_y[i] - ln_y_mean);
            denominator += (x[i] - x_mean) * (x[i] - x_mean);
        }

        let b = if denominator != 0.0 {
            numerator / denominator
        } else {
            0.0
        };
        let ln_a = ln_y_mean - b * x_mean;
        let a = ln_a.exp();

        // フィッティング曲線にマージンを追加
        let threshold: Vec<f32> = (0..n)
            .map(|i| a * (b * i as f32).exp() + self.params.margin)
            .collect();

        threshold
    }

    /// 楽曲認識（アプローチ1：単純カウント）
    pub fn recognize_approach1(&self, query_fingerprint: &Fingerprint) -> Option<(usize, String)> {
        let mut vote_counts: HashMap<usize, usize> = HashMap::new();

        for query_key in &query_fingerprint.line_keys {
            // 最も近いラインキーを検索
            let mut min_distance = usize::MAX;
            let mut best_matches = Vec::new();

            for (db_key, entries) in &self.line_key_db {
                let distance = query_key.hamming_distance(db_key);

                if distance < min_distance {
                    min_distance = distance;
                    best_matches = entries.clone();
                } else if distance == min_distance {
                    best_matches.extend(entries.clone());
                }
            }

            // 投票をカウント
            for entry in best_matches.iter() {
                *vote_counts.entry(entry.id).or_insert(0) += 1;
            }
        }

        // 最も投票数の多い楽曲を選択
        vote_counts
            .iter()
            .max_by_key(|(_, count)| **count)
            .map(|(&song_id, _)| (song_id, self.songs[song_id].clone()))
    }

    /// 楽曲認識（アプローチ2：距離ペナルティ付き）
    pub fn recognize_approach2(&self, query_fingerprint: &Fingerprint) -> Option<(usize, String)> {
        let mut distance_scores: HashMap<usize, usize> = HashMap::new();

        for query_key in &query_fingerprint.line_keys {
            println!("== クエリラインキー: {}", query_key);
            // 各データベースエントリとの距離を計算
            for (db_key, entries) in &self.line_key_db {
                let distance = query_key.hamming_distance(db_key);

                for entry in entries {
                    *distance_scores.entry(entry.id).or_insert(0) += distance;
                }
            }

            // データベースに存在しない楽曲には最大距離を加算
            for song_id in 0..self.songs.len() {
                distance_scores.entry(song_id).or_insert(self.params.b_bits);
            }
        }

        // 最も距離スコアの低い楽曲を選択
        distance_scores
            .iter()
            .min_by_key(|(_, score)| **score)
            .map(|(&song_id, _)| (song_id, self.songs[song_id].clone()))
    }
}
