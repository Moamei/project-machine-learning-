"use strict";

const FIELD_LABELS = {
  age: ["Âge", "Âge en années."],
  sex: ["Sexe", "Catégorie codée du dataset UCI."],
  cp: ["Type de douleur thoracique", "Catégorie codée du type de douleur."],
  trestbps: ["Pression artérielle au repos", "Valeur du dataset, en mmHg."],
  chol: ["Cholestérol sérique", "Valeur du dataset, en mg/dL."],
  fbs: ["Glycémie à jeun > 120 mg/dL", "Indique si la glycémie dépasse le seuil utilisé dans le dataset."],
  restecg: ["Résultat ECG au repos", "Catégorie codée du résultat électrocardiographique."],
  thalach: ["Fréquence cardiaque maximale", "Valeur du dataset, en battements/minute."],
  exang: ["Angine à l’effort", "Indique la présence d’angine pendant l’exercice."],
  oldpeak: ["Dépression ST à l’effort", "Valeur numérique du dataset."],
  slope: ["Pente du segment ST", "Catégorie codée de la pente."],
  ca: ["Nombre de vaisseaux principaux", "Nombre codé dans le dataset, de 0 à 3."],
  thal: ["Résultat thal", "Catégorie codée du dataset UCI."],
  Gender: ["Sexe", "Catégorie présente dans le jeu ILPD."],
  gender: ["Sexe", "Catégorie présente dans le dataset."],
  TB: ["Bilirubine totale", "Valeur du dataset ILPD."],
  DB: ["Bilirubine directe", "Valeur du dataset ILPD."],
  Alkphos: ["Phosphatase alcaline", "Valeur du dataset ILPD."],
  Sgpt: ["Alanine aminotransférase (SGPT)", "Valeur du dataset ILPD."],
  Sgot: ["Aspartate aminotransférase (SGOT)", "Valeur du dataset ILPD."],
  TP: ["Protéines totales", "Valeur du dataset ILPD."],
  ALB: ["Albumine", "Valeur du dataset ILPD."],
  "A/G Ratio": ["Rapport albumine / globuline", "Valeur du dataset ILPD."],
  polyuria: ["Polyurie", "Besoin fréquent d’uriner."],
  polydipsia: ["Polydipsie", "Soif excessive."],
  sudden_weight_loss: ["Perte de poids soudaine", "Symptôme rapporté dans le questionnaire UCI."],
  weakness: ["Faiblesse", "Symptôme rapporté dans le questionnaire UCI."],
  polyphagia: ["Polyphagie", "Faim excessive."],
  genital_thrush: ["Mycose génitale", "Symptôme rapporté dans le questionnaire UCI."],
  visual_blurring: ["Vision trouble", "Symptôme rapporté dans le questionnaire UCI."],
  itching: ["Démangeaisons", "Symptôme rapporté dans le questionnaire UCI."],
  irritability: ["Irritabilité", "Symptôme rapporté dans le questionnaire UCI."],
  delayed_healing: ["Cicatrisation retardée", "Symptôme rapporté dans le questionnaire UCI."],
  partial_paresis: ["Parésie partielle", "Symptôme rapporté dans le questionnaire UCI."],
  muscle_stiffness: ["Raideur musculaire", "Symptôme rapporté dans le questionnaire UCI."],
  alopecia: ["Alopécie", "Symptôme rapporté dans le questionnaire UCI."],
  obesity: ["Obésité", "Symptôme rapporté dans le questionnaire UCI."],
  bp: ["Pression artérielle", "Valeur du dataset, en mmHg."],
  sg: ["Densité urinaire", "Catégorie mesurée dans le dataset."],
  al: ["Albumine urinaire", "Valeur codée du dataset."],
  su: ["Sucre urinaire", "Valeur codée du dataset."],
  rbc: ["Globules rouges urinaires", "Résultat codé du dataset."],
  pc: ["Cellules blanches / pus urinaires", "Résultat codé du dataset."],
  pcc: ["Agrégats cellulaires", "Présence codée dans le dataset."],
  ba: ["Bactéries urinaires", "Présence codée dans le dataset."],
  bgr: ["Glycémie aléatoire", "Valeur du dataset."],
  bu: ["Urée sanguine", "Valeur du dataset."],
  sc: ["Créatinine sérique", "Valeur du dataset."],
  sod: ["Sodium", "Valeur du dataset."],
  pot: ["Potassium", "Valeur du dataset."],
  hemo: ["Hémoglobine", "Valeur du dataset."],
  pcv: ["Volume globulaire", "Valeur du dataset."],
  wbcc: ["Globules blancs", "Valeur du dataset."],
  rbcc: ["Globules rouges", "Valeur du dataset."],
  htn: ["Hypertension", "Valeur consignée dans le dataset."],
  dm: ["Diabète consigné", "Valeur consignée dans le dataset."],
  cad: ["Maladie coronarienne", "Valeur consignée dans le dataset."],
  appet: ["Appétit", "Catégorie consignée dans le dataset."],
  pe: ["Œdème des jambes", "Valeur consignée dans le dataset."],
  ane: ["Anémie", "Valeur consignée dans le dataset."],
};

const OPTION_LABELS = {
  "0": "Non / absent (0)",
  "1": "Oui / présent (1)",
  "1.0": "Oui / présent (1)",
  "2": "Catégorie 2",
  "3": "Catégorie 3",
  "4": "Catégorie 4",
  "6": "Catégorie 6",
  "7": "Catégorie 7",
  Female: "Femme",
  Male: "Homme",
  female: "Femme",
  male: "Homme",
  Yes: "Oui",
  No: "Non",
  yes: "Oui",
  no: "Non",
  normal: "Normal",
  abnormal: "Anormal",
  present: "Présent",
  notpresent: "Absent",
  good: "Bon",
  poor: "Faible",
};

const HEART_OPTION_LABELS = {
  sex: { "0": "Femme (0)", "1": "Homme (1)" },
  cp: {
    "1": "Angine typique (1)",
    "2": "Angine atypique (2)",
    "3": "Douleur non angineuse (3)",
    "4": "Asymptomatique (4)",
  },
  fbs: { "0": "Non (≤ 120 mg/dL)", "1": "Oui (> 120 mg/dL)" },
  restecg: {
    "0": "Normal (0)",
    "1": "Anomalie ST-T (1)",
    "2": "Hypertrophie ventriculaire (2)",
  },
  exang: { "0": "Non", "1": "Oui" },
  slope: { "1": "Montante (1)", "2": "Plate (2)", "3": "Descendante (3)" },
  ca: { "0.0": "0 vaisseau", "1.0": "1 vaisseau", "2.0": "2 vaisseaux", "3.0": "3 vaisseaux" },
  thal: { "3.0": "Normal (3)", "6.0": "Défaut fixe (6)", "7.0": "Défaut réversible (7)" },
};

const diseaseSelect = document.querySelector("#disease");
const fieldsContainer = document.querySelector("#fields");
const form = document.querySelector("#prediction-form");
const submitButton = document.querySelector("#submit-button");
const formError = document.querySelector("#form-error");
const datasetNote = document.querySelector("#dataset-note");
const resultEmpty = document.querySelector("#result-empty");
const resultContent = document.querySelector("#result-content");
const resultLoading = document.querySelector("#result-loading");
const resultError = document.querySelector("#result-error");

let models = [];
let selectedModel = null;

function showError(element, message) {
  element.textContent = message;
  element.hidden = false;
}

function clearErrors() {
  formError.hidden = true;
  resultError.hidden = true;
  formError.textContent = "";
  resultError.textContent = "";
}

function humanize(value) {
  return value.replaceAll("_", " ").replace(/^./, (letter) => letter.toLocaleUpperCase("fr"));
}

function getFieldText(name) {
  return FIELD_LABELS[name] ?? [humanize(name), "Saisissez la valeur attendue par le dataset utilisé."];
}

function getOptionText(field, option) {
  const value = String(option);
  return HEART_OPTION_LABELS[field]?.[value] ?? OPTION_LABELS[value] ?? OPTION_LABELS[value.toLowerCase()] ?? value;
}

function makeField(field, index) {
  const wrapper = document.createElement("div");
  wrapper.className = "field-control";

  const inputId = `field-${index}`;
  const label = document.createElement("label");
  label.htmlFor = inputId;
  const [labelText, helpText] = getFieldText(field.name);
  label.textContent = labelText;

  const help = document.createElement("span");
  help.className = "field-help";
  help.textContent = helpText;

  let input;
  if (field.type === "choice") {
    input = document.createElement("select");
    for (const option of field.options) {
      const optionElement = document.createElement("option");
      optionElement.value = option;
      optionElement.textContent = getOptionText(field.name, option);
      input.append(optionElement);
    }
  } else {
    input = document.createElement("input");
    input.type = "number";
    input.min = String(field.min);
    input.max = String(field.max);
    input.step = String(field.step);
    const decimalPlaces = field.step === 1 ? 0 : String(field.step).split(".")[1]?.length ?? 1;
    input.value = Number(field.default).toFixed(decimalPlaces);
    input.required = true;
    input.inputMode = "decimal";
  }

  input.id = inputId;
  input.name = field.name;
  input.required = true;
  wrapper.append(label, input, help);
  return wrapper;
}

function renderFields(model) {
  selectedModel = model;
  fieldsContainer.replaceChildren(...model.features.map(makeField));
  datasetNote.textContent = `Jeu utilisé : ${model.source} · ${model.dataset_id}`;
  submitButton.disabled = false;
  clearErrors();
  resultContent.hidden = true;
  resultError.hidden = true;
  resultEmpty.hidden = false;
}

function renderResult(result) {
  const label = document.querySelector("#result-label");
  const score = document.querySelector("#result-score");
  const scoreBar = document.querySelector("#result-score-bar");
  label.textContent = result.class_label;

  const scoreValue = result.positive_score;
  if (typeof scoreValue === "number") {
    const formatted = new Intl.NumberFormat("fr-FR", {
      style: "percent",
      maximumFractionDigits: 1,
    }).format(scoreValue);
    score.textContent = formatted;
    scoreBar.style.width = `${Math.max(0, Math.min(1, scoreValue)) * 100}%`;
  } else {
    score.textContent = "Indisponible";
    scoreBar.style.width = "0%";
  }

  resultEmpty.hidden = true;
  resultContent.hidden = false;
}

async function loadModels() {
  try {
    const response = await fetch("/api/models");
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Impossible de charger les modèles.");
    }
    models = payload.models;
    if (!models.length) {
      throw new Error("Aucun modèle n’est disponible.");
    }

    diseaseSelect.replaceChildren();
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.label;
      diseaseSelect.append(option);
    }
    diseaseSelect.disabled = false;
    document.querySelector("#footer-model-count").textContent =
      `· ${models.length} modèles tabulaires`;
    renderFields(models[0]);
  } catch (error) {
    diseaseSelect.replaceChildren(new Option("Modèles indisponibles", ""));
    showError(formError, error.message);
  }
}

diseaseSelect.addEventListener("change", () => {
  const model = models.find((item) => item.id === diseaseSelect.value);
  if (model) {
    renderFields(model);
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearErrors();
  if (!selectedModel) {
    showError(formError, "Choisissez un modèle avant de continuer.");
    return;
  }

  const values = {};
  for (const field of selectedModel.features) {
    const input = form.elements.namedItem(field.name);
    if (!input || !input.reportValidity()) {
      return;
    }
    values[field.name] = field.type === "number" ? Number(input.value) : input.value;
  }

  resultEmpty.hidden = true;
  resultContent.hidden = true;
  resultError.hidden = true;
  resultLoading.hidden = false;
  submitButton.disabled = true;

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ disease: selectedModel.id, values }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "La prédiction a échoué.");
    }
    renderResult(payload);
  } catch (error) {
    resultEmpty.hidden = true;
    showError(resultError, error.message);
  } finally {
    resultLoading.hidden = true;
    submitButton.disabled = false;
  }
});

loadModels();
