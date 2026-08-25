---
type: example
category: coding, cto
description: Few-shot demonstration of the CTO writing, testing, and verifying a Python function.
---

# Example: CTO Writing a Function

## User Request
"Write a Python function to compute the moving average of a list of numbers with a variable window size, handling edge cases where the list is shorter than the window."

### Alternative & Related User Requests
- "Write a Python function to calculate the rolling mean of a dataset."
- "Create a function in Python that takes a list of integers and a window size $N$, and returns the moving average. If the list is empty, return an empty list."
- "Implement a rolling average calculator in Python."
- "Write a function that computes the moving average of a time-series list, where the window size changes dynamically."
- "Create a Python script that calculates the simple moving average (SMA) of stock prices over a 10-day period."
- "Implement a function `moving_avg(data, k)` in Python that handles window sizes larger than the data length by averaging all available elements."

## CTO Process

### 1. Analysis & Design
- **Inputs**: `data` (List[float/int]), `window_size` (int).
- **Outputs**: `List[float]`.
- **Edge Cases**:
  - `data` is empty -> return empty list.
  - `window_size` <= 0 -> raise `ValueError`.
  - `window_size` > len(data) -> return a list where each element is the average of all elements up to that point, or pad. Let's compute the average of whatever elements are available in the window.

### 2. Implementation
```python
def moving_average(data, window_size):
    if not isinstance(window_size, int) or window_size <= 0:
        raise ValueError("Window size must be a positive integer.")
    if not data:
        return []
        
    result = []
    for i in range(len(data)):
        # Determine the boundaries of the window
        start_idx = max(0, i - window_size + 1)
        window_data = data[start_idx:i + 1]
        result.append(sum(window_data) / len(window_data))
    return result
```

### 3. Sandbox Verification
The CTO writes a test script to verify correctness under Layer A assertions:
```python
def test_moving_average():
    # Test standard case
    assert moving_average([1, 2, 3, 4], 2) == [1.0, 1.5, 2.5, 3.5]
    # Test window larger than list
    assert moving_average([1, 2, 3], 5) == [1.0, 1.5, 2.0]
    # Test empty list
    assert moving_average([], 3) == []
    # Test window size 1
    assert moving_average([1, 2, 3], 1) == [1.0, 2.0, 3.0]
    print("All tests passed!")

test_moving_average()
```

### 4. CTO Output to CEO
The CTO returns the verified code and test results in a structured format:
- **Status**: VERIFIED
- **Code**: [moving_average function]
- **Tests Run**: 4 cases, all passed.
