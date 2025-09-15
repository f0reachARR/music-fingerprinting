mod mel_psd;

use mel_psd::*;
use rand::prelude::*;
use std::path::Path;

#[derive(Debug, Clone)]
struct AudioFile {
    path: String,
    name: String,
    sample_rate: u32,
    samples: Vec<f32>,
}

fn load_wav_file<P: AsRef<Path>>(path: P) -> Result<AudioFile, Box<dyn std::error::Error>> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let file_name = path
        .as_ref()
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();

    let reader = hound::WavReader::open(&path)?;
    let spec = reader.spec();

    // モノラル16bitまたは32bit WAVを想定
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .into_samples::<i16>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / i16::MAX as f32)
            .collect(),
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .filter_map(Result::ok)
            .collect(),
    };

    // ステレオの場合はモノラルに変換（簡易的に左チャンネルのみ使用）
    let mono_samples = if spec.channels == 2 {
        samples.iter().step_by(2).cloned().collect()
    } else {
        samples
    };

    Ok(AudioFile {
        path: path_str,
        name: file_name,
        sample_rate: spec.sample_rate,
        samples: mono_samples,
    })
}

// 使用例
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let audio_paths = vec!["audio1.wav", "audio2.wav", "audio3.wav"];

    // パラメータの設定
    let params = FingerprintParams {
        l_sigma: 0.1,
        m_fft: 8192,
        b_bits: 32,
        k_periodograms: 16,
        tau: 0.1,
        margin: 3.0,
        n_f: 4000,
        sample_rate: 44100.0,
    };

    // 認識システムの初期化
    let mut recognition_system = MusicRecognitionSystem::new(params.clone());

    // オーディオを読み取って認識システムに追加
    println!("音声ファイルを読み込み中...");
    let mut audio_files = Vec::new();
    for path in &audio_paths {
        match load_wav_file(path) {
            Ok(audio) => {
                println!(
                    "✓ {} を読み込みました（サンプル数: {}）",
                    audio.name,
                    audio.samples.len()
                );
                audio_files.push(audio);
            }
            Err(e) => {
                println!("✗ {} の読み込みに失敗: {}", path, e);
            }
        }
    }

    if audio_files.is_empty() {
        println!("読み込めた音声ファイルがありません。");
        return Ok(());
    }

    // フィンガープリントの生成と登録
    println!("フィンガープリントを生成中...");
    for audio in &audio_files {
        recognition_system.add_song(audio.name.clone(), &audio.samples);
        println!("✓ {} のフィンガープリントを生成しました。", audio.name);
    }

    // クエリオーディオからフィンガープリントを生成
    let l_sigma_samples = (params.l_sigma * 10.0 * params.sample_rate) as usize;
    let random_end = rand::random_range(0..audio_files[1].samples.len());
    let random_start = random_end - l_sigma_samples;
    let query_audio = audio_files[1].samples[random_start..random_end].to_vec();
    let query_fingerprint = recognition_system.generate_fingerprint(&query_audio);

    // 楽曲認識
    if let Some((song_id, song_name)) = recognition_system.recognize_approach1(&query_fingerprint) {
        println!("認識結果（アプローチ1）: {} (ID: {})", song_name, song_id);
    }

    if let Some((song_id, song_name)) = recognition_system.recognize_approach2(&query_fingerprint) {
        println!("認識結果（アプローチ2）: {} (ID: {})", song_name, song_id);
    }

    Ok(())
}
