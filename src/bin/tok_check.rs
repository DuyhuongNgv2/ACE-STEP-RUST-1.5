use acestep_rust_native::tokenizer::BpeTokenizer;
use std::path::PathBuf;

fn main() {
    let fix: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("fixtures/tokenizer_fixture.json").unwrap()).unwrap();
    for name in ["Qwen3-Embedding-0.6B", "acestep-5Hz-lm-0.6B"] {
        let tok = BpeTokenizer::load(&PathBuf::from(format!("checkpoint/{name}/tokenizer.json"))).unwrap();
        let mut ok = 0;
        let mut total = 0;
        for (sent, ids) in fix[name].as_object().unwrap() {
            total += 1;
            let want: Vec<u32> = ids.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let got = tok.encode(sent);
            if got == want {
                ok += 1;
            } else {
                println!("MISMATCH {name} {sent:?}\n got  {got:?}\n want {want:?}");
            }
        }
        println!("{name}: {ok}/{total}");
    }
}
