use runnet::{Model, Tensor};
use serde_json::Value;

const FOLDER: &str = "tests/fixtures";
const TOLERANCE: f64 = 1e-4;

struct Check {
    inputs: Vec<Tensor>,
    outputs: Vec<(String, Tensor)>,
}

fn read_check(name: &str) -> Check {
    let text = std::fs::read_to_string(format!("{}/{}.json", FOLDER, name)).expect("check file");
    let check: Value = serde_json::from_str(&text).expect("check json");
    let read_list = |key: &str| -> Vec<(String, Tensor)> {
        check[key]
            .as_array()
            .expect("tensor list")
            .iter()
            .map(|value| {
                (
                    value["name"].as_str().expect("name").to_string(),
                    read_tensor(value),
                )
            })
            .collect()
    };
    Check {
        inputs: read_list("inputs")
            .into_iter()
            .map(|(_, tensor)| tensor)
            .collect(),
        outputs: read_list("outputs"),
    }
}

fn read_tensor(value: &Value) -> Tensor {
    let shape: Vec<usize> = value["shape"]
        .as_array()
        .expect("shape")
        .iter()
        .map(|size| size.as_u64().expect("size") as usize)
        .collect();
    let numbers = value["values"].as_array().expect("values");
    match value["kind"].as_str() {
        Some("bool") => Tensor::from_bools(
            shape,
            numbers
                .iter()
                .map(|number| number.as_i64().expect("bool") != 0)
                .collect::<Vec<_>>(),
        ),
        Some("int") => Tensor::from_ints(
            shape,
            numbers
                .iter()
                .map(|number| number.as_i64().expect("int"))
                .collect::<Vec<_>>(),
        ),
        _ => Tensor::from_floats(
            shape,
            numbers
                .iter()
                .map(|number| number.as_f64().expect("float") as f32)
                .collect::<Vec<_>>(),
        ),
    }
}

fn get_values(tensor: &Tensor) -> Vec<f64> {
    match (tensor.floats(), tensor.ints()) {
        (Ok(values), _) => values.iter().map(|value| *value as f64).collect(),
        (_, Ok(values)) => values.iter().map(|value| *value as f64).collect(),
        _ => unreachable!("a tensor holds floats or integers"),
    }
}

fn assert_same(name: &str, found: &Tensor, expected: &Tensor) {
    assert_eq!(found.shape(), expected.shape(), "shape of {}", name);
    assert_eq!(
        found.ints().is_ok(),
        expected.ints().is_ok(),
        "number kind of {}",
        name
    );
    for (at, (found, expected)) in get_values(found)
        .iter()
        .zip(get_values(expected))
        .enumerate()
    {
        let allowed = TOLERANCE * expected.abs().max(1.0);
        assert!(
            (found - expected).abs() <= allowed,
            "{} value {} is {} but should be {}",
            name,
            at,
            found,
            expected
        );
    }
}

fn assert_case(name: &str) {
    let check = read_check(name);
    let model = Model::load(format!("{}/{}.onnx", FOLDER, name)).expect("model");
    let outputs = model.run(check.inputs).expect("run");
    assert_eq!(outputs.len(), check.outputs.len());
    for (found, (output_name, expected)) in outputs.iter().zip(&check.outputs) {
        assert_same(output_name, found, expected);
    }
}

#[test]
fn math_layers_match_onnx() {
    assert_case("math");
}

#[test]
fn arithmetic_layers_match_onnx() {
    assert_case("arithmetic");
}

#[test]
fn compare_layers_match_onnx() {
    assert_case("compare");
}

#[test]
fn mod_layers_match_onnx() {
    assert_case("mod");
}

#[test]
fn bool_inputs_match_onnx() {
    assert_case("bool");
}

#[test]
fn bool_mask_and_mod_shape_match_onnx() {
    assert_case("mod_mask");
}

#[test]
fn bools_make_a_tensor_and_come_back() {
    let tensor = Tensor::from_bools([2], [true, false]);

    assert_eq!(tensor.shape(), [2]);
    assert_eq!(tensor.to_bools().expect("bools"), [true, false]);
}

#[test]
fn an_empty_bool_tensor_is_allowed() {
    let tensor = Tensor::from_bools([0], []);

    assert!(tensor.to_bools().expect("bools").is_empty());
}

#[test]
fn floats_are_not_read_as_bools() {
    assert!(Tensor::from_floats([1], [1.0]).to_bools().is_err());
}

fn run_mod_edges(left: [i64; 5], right: [i64; 5], x: [f32; 2]) -> Vec<Tensor> {
    Model::load(format!("{}/mod_edges.onnx", FOLDER))
        .expect("model")
        .run([
            Tensor::from_ints([5], left),
            Tensor::from_ints([5], right),
            Tensor::from_floats([2], x),
        ])
        .expect("run")
}

#[test]
fn mod_follows_the_divisor_sign_and_fmod_follows_the_dividend_sign() {
    let outputs = run_mod_edges([7, -7, 7, -7, 5], [3, 3, -3, -3, 0], [0.0; 2]);

    assert_eq!(outputs[0].ints().expect("ints")[..4], [1, 2, -2, -1]);
    assert_eq!(outputs[1].ints().expect("ints")[..4], [1, -1, 1, -1]);
}

#[test]
fn mod_by_zero_gives_zero() {
    let outputs = run_mod_edges([7, -7, 7, -7, 5], [3, 3, -3, -3, 0], [0.0; 2]);

    assert_eq!(outputs[0].ints().expect("ints")[4], 0);
    assert_eq!(outputs[1].ints().expect("ints")[4], 0);
}

#[test]
fn mod_of_floats_and_ints_gives_floats() {
    let outputs = run_mod_edges([0; 5], [1; 5], [7.5, -7.5]);

    assert_eq!(outputs[2].floats().expect("floats"), [1.5, -1.5]);
}

#[test]
fn float_mod_without_fmod_is_refused() {
    let model = Model::load(format!("{}/float_mod.onnx", FOLDER)).expect("model");

    let result = model.run([
        Tensor::from_floats([2], [1.0, 2.0]),
        Tensor::from_floats([2], [1.0, 1.0]),
    ]);

    assert!(matches!(
        result,
        Err(runnet::Error::WrongInput { layer: Some(layer), .. }) if layer == "Mod"
    ));
}

#[test]
fn conv_layers_match_onnx() {
    assert_case("conv");
}

#[test]
fn linear_layers_match_onnx() {
    assert_case("linear");
}

#[test]
fn pool_layers_match_onnx() {
    assert_case("pool");
}

#[test]
fn reduce_layers_match_onnx() {
    assert_case("reduce");
}

#[test]
fn normalize_layers_match_onnx() {
    assert_case("normalize");
}

#[test]
fn shape_layers_match_onnx() {
    assert_case("shape");
}

#[test]
fn select_layers_match_onnx() {
    assert_case("select");
}

#[test]
fn constant_layers_match_onnx() {
    assert_case("constant");
}

#[test]
fn every_weight_format_matches_onnx() {
    assert_case("weights");
}

#[test]
fn shared_values_and_listed_weights_match_onnx() {
    assert_case("graph");
}

#[test]
fn small_model_matches_onnx() {
    assert_case("small_model");
}
