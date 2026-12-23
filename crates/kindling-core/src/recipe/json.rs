//! Shared recipes as `model.json` text with exactly one variant.

use super::{RecipeError, engine_at_least, is_valid_model_name};
use serde_json::{Map, Value, json};

/// First `tesserax` that keeps a KV size stated in `model.json`.
pub const MIN_TESSERAX_JSON_RECIPE: &str = "0.8.20";

const TABLES: &[&str] = &["weights", "lower", "draft", "serve", "config"];
const DOC_KEYS: &[&str] = &["$schema", "schema", "kind", "model", "base", "variants"];
const VARIANT_KEYS: &[&str] = &[
    "name",
    "label",
    "note",
    "default",
    "status",
    "min_tesserax",
    "requires",
    "size",
];
const KV_KEYS: &[&str] = &["slots", "max_model_len", "kv_dtype"];

/// Whether recipe text is JSON. TOML never starts with `{`.
pub fn is_json_recipe(text: &str) -> bool {
    text.trim_start().starts_with('{')
}

/// The file name `tesserax --recipe <dir>` expects for this text.
pub fn recipe_file_name(text: &str) -> &'static str {
    match is_json_recipe(text) {
        true => "model.json",
        false => "recipe.toml",
    }
}

/// The recipe and `--profile` to run, picked by engine version.
pub fn pick_recipe<'a>(
    toml: &'a str,
    json: Option<&'a str>,
    profile: Option<&'a str>,
    tesserax: &str,
) -> (&'a str, Option<&'a str>) {
    match json.filter(|j| !j.trim().is_empty()) {
        Some(j)
            if toml.trim().is_empty() || engine_at_least(tesserax, MIN_TESSERAX_JSON_RECIPE) =>
        {
            (j, None)
        }
        _ => (toml, profile),
    }
}

/// Recipe text in either format as one table.
pub fn parse_recipe(text: &str) -> Result<toml::Table, RecipeError> {
    if !is_json_recipe(text) {
        return toml::from_str(text).map_err(|e| RecipeError::new(format!("invalid TOML: {e}")));
    }
    let doc: Value =
        serde_json::from_str(text).map_err(|e| RecipeError::new(format!("invalid JSON: {e}")))?;
    toml::Table::try_from(flatten(&doc)?)
        .map_err(|e| RecipeError::new(format!("invalid recipe value: {e}")))
}

/// Merges `base` and the only variant into one flat recipe.
fn flatten(doc: &Value) -> Result<Value, RecipeError> {
    let schema = doc["schema"].as_str().unwrap_or_default();
    if doc["kind"] != "model" || !schema.starts_with("2.") {
        return Err(RecipeError::new(
            "a JSON recipe needs `\"kind\": \"model\"` and a 2.x `schema`",
        ));
    }
    check_keys(doc, "model.json", &[DOC_KEYS])?;
    let id = doc["model"]["id"]
        .as_str()
        .ok_or_else(|| RecipeError::new("missing required `model.id`"))?;
    let variant = match doc["variants"].as_array().map(Vec::as_slice) {
        Some([one]) => one,
        _ => return Err(RecipeError::new("`variants` must hold exactly one variant")),
    };
    check_keys(variant, "variants[0]", &[VARIANT_KEYS, TABLES])?;

    let mut flat = json!({ "name": id });
    if let Some(about) = doc["model"].get("summary") {
        flat["about"] = about.clone();
    }
    if let Some(base) = doc.get("base") {
        check_keys(base, "base", &[&["min_tesserax"], TABLES])?;
        merge_tables(&mut flat, base);
    }
    merge_tables(&mut flat, variant);
    let flat = without_nulls(&flat);
    let serve = &flat["serve"];
    if let Some(key) = KV_KEYS.iter().find(|k| serve.get(k).is_none())
        && serve.get("kv_cache_tokens").is_some()
    {
        return Err(RecipeError::new(format!(
            "`serve` states kv_cache_tokens without {key}"
        )));
    }
    Ok(flat)
}

fn check_keys(value: &Value, ctx: &str, allowed: &[&[&str]]) -> Result<(), RecipeError> {
    let map = value
        .as_object()
        .ok_or_else(|| RecipeError::new(format!("`{ctx}` must be an object")))?;
    match map
        .keys()
        .find(|k| !allowed.iter().any(|a| a.contains(&k.as_str())))
    {
        Some(key) => Err(RecipeError::new(format!("disallowed key `{key}` in {ctx}"))),
        None => Ok(()),
    }
}

fn merge_tables(flat: &mut Value, patch: &Value) {
    for &key in TABLES {
        if let Some(part) = patch.get(key) {
            merge(&mut flat[key], part);
        }
    }
}

/// Objects merge. Anything else replaces, as in the engine's resolver.
fn merge(dst: &mut Value, patch: &Value) {
    match (dst.as_object_mut(), patch.as_object()) {
        (Some(d), Some(p)) => {
            for (k, v) in p {
                merge(d.entry(k).or_insert(Value::Null), v);
            }
        }
        _ => *dst = patch.clone(),
    }
}

fn without_nulls(v: &Value) -> Value {
    let keep = |v: &&Value| !v.is_null();
    match v {
        Value::Array(items) => items.iter().filter(keep).map(without_nulls).collect(),
        Value::Object(map) => map
            .iter()
            .filter(|(_, v)| !v.is_null())
            .map(|(k, v)| (k.clone(), without_nulls(v)))
            .collect::<Map<_, _>>()
            .into(),
        other => other.clone(),
    }
}

/// Writes a flat recipe without profiles as `model.json` text.
pub fn model_json(flat: &Value, workload: &str, variant: &str) -> Result<String, RecipeError> {
    let flat = without_nulls(flat);
    let name = flat["name"].as_str().unwrap_or(variant);
    let id = model_id(name);
    let mut model = json!({
        "id": id, "title": name, "workload": workload, "default_model_name": name,
    });
    if let Some(about) = flat.get("about") {
        model["summary"] = about.clone();
    }
    let mut only = json!({ "name": variant });
    for &key in TABLES {
        let part = flat
            .get(key)
            .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()));
        if let Some(part) = part {
            only[key] = part.clone();
        }
    }
    // The served name defaults to the id: keep the old.
    if id != name && is_valid_model_name(name) && only["serve"].get("served_model_name").is_none() {
        only["serve"]["served_model_name"] = json!(name);
    }
    let doc = json!({ "schema": "2.0.1", "kind": "model", "model": model, "variants": [only] });
    flatten(&doc)?;
    Ok(format!("{doc:#}\n"))
}

/// `name` within the schema's `^[a-z0-9][a-z0-9.-]*$`.
fn model_id(name: &str) -> String {
    let slug: String = name
        .to_ascii_lowercase()
        .chars()
        .map(|c| match c {
            'a'..='z' | '0'..='9' | '.' | '-' => c,
            _ => '-',
        })
        .collect();
    match slug.trim_start_matches(['.', '-']) {
        "" => "recipe".into(),
        id => id.into(),
    }
}
