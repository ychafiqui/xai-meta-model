from sklearn.metrics import auc as auc_score
from scipy.stats import kendalltau
import numpy as np
from sklearn.linear_model import LinearRegression
from .pred import class_proba

def hard_rationale_selection(token_weights, method='elbow', n=None, threshold=None):
    # Sort by weight descending, but keep index information
    sorted_token_weights = sorted(token_weights, key=lambda x: x[2], reverse=True)
    # Extract sorted indices and scores (ignore token)
    indices = [x[0] for x in sorted_token_weights]
    scores  = np.array([x[2] for x in sorted_token_weights])

    if method == 'elbow':
        if len(scores) < 2:
            elbow_idx = 1
        else:
            # Fit linear regression to find elbow
            model = LinearRegression()
            X = np.arange(len(scores)).reshape(-1, 1)
            model.fit(X, scores)

            residuals = model.predict(X).flatten() - scores
            elbow_idx = np.argmax(residuals[1:]) + 1

        # Return *positions*, not tokens
        important_positions = indices[:elbow_idx]

    elif method == 'top_n':
        if n is None:
            raise ValueError("Top-N method requires parameter n")
        important_positions = indices[:n]

    elif method == 'threshold':
        if threshold is None:
            raise ValueError("Threshold method requires parameter 'threshold'")
        # keep all tokens with score >= threshold
        important_positions = [x[0] for x in sorted_token_weights if x[2] >= threshold]

    else:
        raise ValueError(f"Invalid method: {method}")
    
    return important_positions

def comprehensivness(tokenizer, pipe, predicted_class, xai_token_importance, proba_dict, prediction_cache, method='elbow', n=None, threshold=None):
    predicted_class_proba = proba_dict[predicted_class]

    xai_token_importance2 = xai_token_importance.copy()

    tokens = [x[1] for x in xai_token_importance]
    important_positions = hard_rationale_selection(xai_token_importance2, method=method, n=n, threshold=threshold)

    # Remove tokens at those positions
    tokens_after_removal = [
        tok for i, tok in enumerate(tokens)
        if i not in important_positions
    ]
    comment_without_xai = tokenizer.convert_tokens_to_string(tokens_after_removal)
    
    if comment_without_xai not in prediction_cache:
        new_probability = class_proba(pipe, comment_without_xai)[predicted_class]
        prediction_cache[comment_without_xai] = new_probability
    else:
        new_probability = prediction_cache[comment_without_xai]

    return predicted_class_proba - new_probability

def sufficiency(tokenizer, pipe, predicted_class, xai_token_importance, proba_dict, prediction_cache, method='elbow', n=None, threshold=None):
    predicted_class_proba = proba_dict[predicted_class]

    xai_token_importance2 = xai_token_importance.copy()
    
    tokens = [x[1] for x in xai_token_importance]
    important_positions = hard_rationale_selection(xai_token_importance2, method=method, n=n, threshold=threshold)

    # only keep the important tokens
    important_tokens_only = [
        tok for i, tok in enumerate(tokens)
        if i in important_positions
    ]
    comment_with_xai_only = tokenizer.convert_tokens_to_string(important_tokens_only)

    # predict the comment with only the important tokens
    if comment_with_xai_only not in prediction_cache.keys():
        new_probability = class_proba(pipe, comment_with_xai_only)[predicted_class]
        prediction_cache[comment_with_xai_only] = new_probability
    else:
        new_probability = prediction_cache[comment_with_xai_only]

    return predicted_class_proba - new_probability

def correlation_leave_one_out(tokenizer, pipe, predicted_class, xai_token_importance, proba_dict, prediction_cache):
    predicted_class_proba = proba_dict[predicted_class]

    tokens = [x[1] for x in xai_token_importance]

    # Calculate LOO scores
    loo_scores = []
    for i in range(len(tokens)):
        # Remove tokens at that position
        tokens_after_removal = [
            t for j, t in enumerate(tokens)
            if j != i
        ]
        comment_without_token = tokenizer.convert_tokens_to_string(tokens_after_removal)
        # Predict the comment without the token
        if comment_without_token not in prediction_cache.keys():
            new_probability = class_proba(pipe, comment_without_token)[predicted_class]
            prediction_cache[comment_without_token] = new_probability
        else:
            new_probability = prediction_cache[comment_without_token]
        loo_score = predicted_class_proba - new_probability
        loo_scores.append(loo_score)

    # Calculate Kendall rank correlation coefficient
    xai_scores = [x[2] for x in xai_token_importance]
    tau, _ = kendalltau(xai_scores, loo_scores)
    return tau

def insertion_auc(tokenizer, pipe, predicted_class, xai_token_importance, prediction_cache):
    # Extract tokens and their original positions directly from xai_token_importance
    tokens_with_positions = [(x[1], x[0]) for x in xai_token_importance]  # (token, original_position)

    # Sort tokens by importance (weight) in descending order
    sorted_tokens_with_positions = sorted(
        tokens_with_positions, 
        key=lambda x: next(weight for idx, token, weight in xai_token_importance if token == x[0]), 
        reverse=True
    )

    current_tokens = [] # hold the progressively built sequence
    auc_scores = []
    for i in range(1, len(sorted_tokens_with_positions) + 1):
        current_tokens.append(sorted_tokens_with_positions[i - 1]) # Add the next most important token
        current_tokens_sorted = sorted(current_tokens, key=lambda x: x[1]) # Sort the current tokens by their original position

        # Create the final token list with tokens placed in their correct positions
        inserted_tokens = [token for token, _ in current_tokens_sorted]
        inserted_comment = tokenizer.convert_tokens_to_string(inserted_tokens) # Convert the inserted tokens into a string

        if inserted_comment not in prediction_cache.keys():
            new_probability = class_proba(pipe, inserted_comment)[predicted_class]
            prediction_cache[inserted_comment] = new_probability
        else:
            new_probability = prediction_cache[inserted_comment]
        auc_scores.append(new_probability)
    auc = auc_score(range(1, len(auc_scores) + 1), auc_scores) / len(auc_scores)
    return auc

def deletion_auc(tokenizer, pipe, predicted_class, xai_token_importance, prediction_cache):
    tokens = [x[1] for x in xai_token_importance]
    tokens_copy = tokens.copy()
    # Sort tokens by importance in descending order
    sorted_tokens = [x[1] for x in sorted(xai_token_importance, key=lambda x: x[2], reverse=True)]
    auc_scores = []
    for token in sorted_tokens:
        tokens_copy.remove(token) # Remove the token
        remaining_tokens = tokens_copy.copy()
        remaining_comment = tokenizer.convert_tokens_to_string(remaining_tokens)
        if remaining_comment not in prediction_cache.keys():
            new_probability = class_proba(pipe, remaining_comment)[predicted_class]
            prediction_cache[remaining_comment] = new_probability
        else:
            new_probability = prediction_cache[remaining_comment]
        auc_scores.append(new_probability)
    auc = auc_score(range(1, len(auc_scores) + 1), auc_scores) / len(auc_scores)
    return auc

def combined_metric(comp, suff, corr_loo, ins_auc, del_auc):
    return (comp + (1 - suff) + ((corr_loo + 1) / 2) + ins_auc + (1 - del_auc)) / 5