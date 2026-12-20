use super::*;

#[test]
fn embedded_keyring_loads() {
    let kr = release_keyring();
    assert!(!kr.mldsa87.is_empty());
    assert!(!kr.ed25519.is_empty());
}

#[test]
fn mldsa87_roundtrip() {
    let seed = [7u8; 32];
    let pk = derive_mldsa87_pubkey(&seed);
    let kr = ReleaseKeyring::from_mldsa87(vec![pk]);
    let msg = br#"{"name":"tesserax","version":"0.8.3"}"#;
    let sig = sign_manifest_mldsa87(&seed, msg);
    assert_eq!(
        verify_manifest_signature(msg, &sig, &kr).unwrap(),
        SignatureAlgorithm::MlDsa87
    );
    assert!(verify_manifest_signature(b"tampered", &sig, &kr).is_err());
}
