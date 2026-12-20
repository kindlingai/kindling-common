use super::*;

fn voice_text(cum: [u64; 12], chunks: u64, misses: u64, barge: u64) -> String {
    let les = [
        "0.2", "0.3", "0.4", "0.5", "0.6", "0.8", "1", "1.5", "2", "3", "5", "+Inf",
    ];
    let mut s = String::from("# TYPE tessera:realtime_voice_to_voice_seconds histogram\n");
    for (le, c) in les.iter().zip(cum) {
        s += &format!("tessera:realtime_voice_to_voice_seconds_bucket{{le=\"{le}\"}} {c}\n");
    }
    s += &format!(
        "tessera:asr_stream_chunks_total {chunks}\n\
         tessera:asr_stream_chunk_deadline_misses_total {misses}\n\
         tessera:realtime_barge_in_total {barge}\n"
    );
    s
}

#[test]
fn voice_parse_merges() {
    let cum = [1, 3, 3, 6, 6, 7, 7, 8, 8, 10, 12, 15];
    let v = parse_prometheus_voice(&voice_text(cum, 40, 2, 5));
    // Cells 3s..5s and 5s..+Inf merge: 15 - 10.
    assert_eq!(v.hist, Some([1, 2, 0, 3, 0, 1, 0, 1, 0, 2, 5]));
    assert_eq!(
        (v.asr_chunks, v.asr_misses, v.barge_ins),
        (Some(40), Some(2), Some(5))
    );

    for body in invalid_histograms(cum) {
        assert_eq!(parse_prometheus_voice(&body).hist, None, "{body}");
    }
    assert_eq!(
        parse_prometheus_voice("tessera:prompt_tokens_total 3\n"),
        VoiceReading::default()
    );
}

fn invalid_histograms(cum: [u64; 12]) -> [String; 2] {
    let full = voice_text(cum, 1, 0, 0);
    let missing: String = full
        .lines()
        .filter(|l| !l.contains("le=\"0.8\""))
        .collect::<Vec<_>>()
        .join("\n");
    let shrinking = voice_text([1, 3, 2, 6, 6, 7, 7, 8, 8, 10, 12, 15], 1, 0, 0);
    [missing, shrinking]
}
