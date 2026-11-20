class DataScaling:
    def __init__(self, start, diff, s_year, e_year):
        self.start = start
        self.diff = diff
        self.s_year = s_year
        self.e_year = e_year

    def applies_to(self, year):
        return self.s_year <= year <= self.e_year
    
    def __repr__(self):
        return f'DataScaling for {self.s_year} to {self.e_year}'
    
class DataScalingContainer:
    def __init__(self):
        self.items = []

    def add(self, scaling):
        self.items.append(scaling)

    def get_for_year(self, year):
        ### returns the first (should also be the only one)

        for item in self.items:
            if item.applies_to(year):
                return item
        raise ValueError(f'No scaling found for {year}')
    
    def __len__(self):
        return len(self.items)

    def __repr__(self):
        return f'{self.__class__.__name__}(items={len(self)})'