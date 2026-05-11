from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from lime import lime_text
import shap
from captum.attr import IntegratedGradients as CaptumIG, DeepLift
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np

class LimeExplainer:
    def __init__(self, model_name, device, random_state=0):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.random_state = random_state
        self.explainer = lime_text.LimeTextExplainer(class_names=list(self.model.config.label2id.keys()), 
                            split_expression=self.tokenize, feature_selection='none', random_state=self.random_state)

    def predictor(self, texts):
        local_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        inputs = local_tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
        outputs = self.model(**inputs)
        probas = F.softmax(outputs.logits, dim=1).detach().cpu().numpy()
        return probas

    def tokenize(self, text):
        local_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokens = local_tokenizer.tokenize(text)
        for i, token in enumerate(tokens):
            if token.startswith("##"):
                tokens[i] = tokens[i][2:]
        return tokens

    def explain(self, text, label, num_samples=50, normalize=True):
        label_id = self.model.config.label2id[label]
        local_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokens = local_tokenizer.tokenize(text)
        reconstructed_text = local_tokenizer.decode(local_tokenizer.convert_tokens_to_ids(tokens))
        
        # these two lines are used to make sure random state works
        self.explainer.random_state = np.random.RandomState(self.random_state)
        self.explainer.base.random_state = self.explainer.random_state
        
        start = time.time()
        exp = self.explainer.explain_instance(reconstructed_text, self.predictor, num_samples=num_samples, labels=[label_id])
        end = time.time()
        lime_time = end - start
        lime_exp = exp.as_list(self.model.config.label2id[label])
        lime_exp_dict = dict(lime_exp)

        if normalize:
            min_score = min(lime_exp_dict.values())
            max_score = max(lime_exp_dict.values())
            if max_score > 1 or min_score < -1:
                for token in lime_exp_dict.keys():
                    lime_exp_dict[token] = 2 * (lime_exp_dict[token] - min_score) / (max_score - min_score) - 1
        
        lime_exp = [[i, token, lime_exp_dict.get(token, lime_exp_dict.get(token[2:], 0))] for i, token in enumerate(tokens)]
        return lime_exp, lime_time
    
class ShapExplainer:
    def __init__(self, model_name, device, max_evals=50, random_state=0):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        polarities = list(self.model.config.id2label.values())
        pipe = pipeline("text-classification", model=self.model, tokenizer=self.tokenizer, device=device, top_k=None)
        self.explainer = shap.Explainer(pipe, self.tokenizer, algorithm="partition", output_names=polarities, 
                            max_evals=max_evals, seed=random_state)

    def explain(self, text, label, normalize=True):
        local_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokens = local_tokenizer.tokenize(text)
        start = time.time()
        shap_values = self.explainer([text])
        end = time.time()
        shap_time = end - start
        values = shap_values.values[0].tolist()[1:-1]
        polarity_idx = self.model.config.label2id[label]

        if normalize:
            min_score = min(values, key=lambda x: x[polarity_idx])[polarity_idx]
            max_score = max(values, key=lambda x: x[polarity_idx])[polarity_idx]
            if max_score > 1 or min_score < -1:
                values = [[token, 2 * (value[polarity_idx] - min_score) / (max_score - min_score) - 1] for token, value in zip(tokens, values)]
        
        shap_exp = []
        for i, (token, value) in enumerate(zip(tokens, values)):
            shap_exp.append([i, token, value[polarity_idx]])
        return shap_exp, shap_time

class IgExplainer:
    def __init__(self, model_name, device):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

        def forward_func(input_embeds):
            outputs = self.model(inputs_embeds=input_embeds)
            return torch.softmax(outputs.logits, dim=-1)
        
        self.explainer = CaptumIG(forward_func)

    def explain(self, text, label, normalize=True):
        local_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokens = local_tokenizer.tokenize(text)
        input_ids = local_tokenizer.convert_tokens_to_ids(tokens)
        input_ids = torch.tensor(input_ids).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embeddings = self.model.get_input_embeddings()(input_ids)

        start = time.time()
        polarity_idx = self.model.config.label2id[label]
        attributions, _ = self.explainer.attribute(
            inputs=embeddings,
            baselines=torch.zeros_like(embeddings).to(self.device),
            target=polarity_idx,
            return_convergence_delta=True,
        )
        attributions = attributions.sum(dim=-1).squeeze(0)
        scores = attributions.cpu().detach().numpy()
        end = time.time()
        ig_time = end - start

        if normalize:
            min_score = scores.min()
            max_score = scores.max()
            if max_score > 1 or min_score < -1:
                scores = 2 * (scores - min_score) / (max_score - min_score) - 1

        ig_exp = []
        for i, (token, score) in enumerate(zip(tokens, scores)):
            ig_exp.append([i, token, score])
        return ig_exp, ig_time

class DeepLiftExplainer:
    def __init__(self, model_name, device):
        class ModelWrapper(nn.Module):
            def __init__(self, model, embedding_layer):
                super().__init__()
                self.model = model
                self.embedding_layer = embedding_layer

            def forward(self, embeddings, attention_mask=None):
                outputs = self.model(inputs_embeds=embeddings, attention_mask=attention_mask)
                return outputs.logits
            
        self.model_name = model_name
        self.device = device
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.embedding_layer = self.model.get_input_embeddings()
        self.wrapper_model = ModelWrapper(self.model, self.embedding_layer).to(device)
        self.explainer = DeepLift(self.wrapper_model)

    def explain(self, text, label, normalize=True):
        local_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokens = local_tokenizer.tokenize(text)

        # Prepare input
        inputs = local_tokenizer(text, return_tensors="pt", add_special_tokens=False, padding=True, truncation=True)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        # Get embeddings and set requires_grad
        with torch.no_grad():
            embeddings = self.embedding_layer(input_ids)

        start = time.time()
        polarity_idx = self.model.config.label2id[label]

        attributions = self.explainer.attribute(
            inputs=embeddings,
            baselines=torch.zeros_like(embeddings).to(self.device),
            target=polarity_idx, # Specify the class index
            additional_forward_args=(attention_mask,)
        )
        scores = attributions.sum(dim=-1)[0].cpu().detach().numpy()
        # if normalize, normalize the scores between -1 and 1
        if normalize:
            min_score = scores.min()
            max_score = scores.max()
            if max_score > 1 or min_score < -1:
                scores = 2 * (scores - min_score) / (max_score - min_score) - 1
        dl_exp = []
        for i, (token, score) in enumerate(zip(tokens, scores.tolist())):
            dl_exp.append([i, token, score])
        end = time.time()
        dl_time = end - start

        return dl_exp, dl_time

class EnsembleExplainer:
    def __init__(self, model_name, device, random_state=0,
                 islime=True, isshap=True, isig=True, isdl=True):
        if islime:
            self.lime_explainer = LimeExplainer(model_name, device, random_state=random_state)
        if isshap:
            self.shap_explainer = ShapExplainer(model_name, device, random_state=random_state)
        if isig:
            self.ig_explainer = IgExplainer(model_name, device)
        if isdl:
            self.dl_explainer = DeepLiftExplainer(model_name, device)

    def explain(self, lime_weight=None, shap_weight=None, ig_weight=None, dl_weight=None, 
                lime_results=None, shap_results=None, ig_results=None, dl_results=None):

        tokens = [lime_result[1] for lime_result in lime_results]
        lime_scores = [lime_result[2] for lime_result in lime_results] if lime_results else []
        shap_scores = [shap_result[2] for shap_result in shap_results] if shap_results else []
        ig_scores = [ig_result[2] for ig_result in ig_results] if ig_results else []
        dl_scores = [dl_result[2] for dl_result in dl_results] if dl_results else []

        exai_exp_simple_mean, exai_exp_weighed, exai_exp_median = [], [], []
        
        for i, token in enumerate(tokens):
            scores = []

            if len(lime_scores) > 0:
                lime_score = lime_scores[i]
                scores.append(lime_score)
            if len(shap_scores) > 0:
                shap_score = shap_scores[i]
                scores.append(shap_score)
            if len(ig_scores) > 0:
                ig_score = ig_scores[i]
                scores.append(ig_score)
            if len(dl_scores) > 0:
                dl_score = dl_scores[i]
                scores.append(dl_score)

            nb_exp = len(scores)
            exai_exp_simple_mean.append([i, token, sum(scores) / nb_exp])

            # if all weights are None, assign equal weights
            if all(weight is None for weight in [lime_weight, shap_weight, ig_weight, dl_weight]):
                lime_weight = 1 / nb_exp if len(lime_scores) > 0 else None
                shap_weight = 1 / nb_exp if len(shap_scores) > 0 else None
                ig_weight = 1 / nb_exp if len(ig_scores) > 0 else None
                dl_weight = 1 / nb_exp if len(dl_scores) > 0 else None
            
            weights = []
            if len(lime_scores) > 0: weights.append(lime_weight)
            if len(shap_scores) > 0: weights.append(shap_weight)
            if len(ig_scores) > 0: weights.append(ig_weight)
            if len(dl_scores) > 0: weights.append(dl_weight)

            exai_exp_weighed.append([i, token, sum(score * weight for score, weight in zip(scores, weights))])

            exai_exp_median.append([i, token, np.median(scores, axis=0)])

        return exai_exp_simple_mean, exai_exp_weighed, exai_exp_median