---
type: example
category: coding, cto, debugging
description: Few-shot demonstration of the CTO diagnosing a Python runtime error, writing a test, and fixing it.
---

# Example: CTO Debugging an Error

## User Request
"The following code is raising a `ZeroDivisionError` when the input list contains only zeros. Fix it."

### Alternative & Related User Requests
- "I'm getting a division by zero error in my normalization function. Here is the code: [code]. How do I fix it?"
- "Normalize a list in Python, but handle the case where the sum of the list is zero."
- "Fix this Python function so it doesn't crash when it receives all zeros: [code]."
- "My list normalization code fails on empty lists or lists with only 0s. Please debug and resolve."
- "Write a robust normalization function in Python that safely handles zero-sum inputs."
- "Fix `ZeroDivisionError` in the following list comprehension: `[x / sum(data) for x in data]`."
```python
def normalize_list(data):
    total = sum(data)
    return [x / total for x in data]
```

## CTO Process

### 1. Diagnostic Analysis
- **Error**: `ZeroDivisionError: division by zero`
- **Cause**: If `sum(data)` is `0` (which happens if the list is empty or contains only zeros), `total` is `0`, leading to division by zero in the list comprehension.
- **Resolution**: If the sum is zero, we should return a list of zeros (if the list has elements) or an empty list (if the list is empty) to represent a uniform distribution.

### 2. Implementation of Fix
```python
def normalize_list(data):
    if not data:
        return []
    total = sum(data)
    if total == 0:
        # If all elements are zero, return a uniform distribution or all zeros
        return [0.0 for _ in data]
    return [x / total for x in data]
```

### 3. Sandbox Verification
The CTO writes a test script containing the regression case:
```python
def test_normalize_list():
    # Test standard case
    assert normalize_list([1, 2, 3, 4]) == [0.1, 0.2, 0.3, 0.4]
    # Test all-zeros case (the regression case)
    assert normalize_list([0, 0, 0]) == [0.0, 0.0, 0.0]
    # Test empty list
    assert normalize_list([]) == []
    print("All debugging tests passed!")

test_normalize_list()
```

### 4. CTO Output to CEO
The CTO reports the diagnosis, the code changes, and the verification status.
